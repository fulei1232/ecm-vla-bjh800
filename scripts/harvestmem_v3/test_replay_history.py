"""CPU-only regression tests for history delivery, including short final chunks."""
import ast
import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


def load_functions(filename, names, scope):
    tree = ast.parse(Path(__file__).with_name(filename).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), scope)


def replay(length=150):
    return {'frames': [{'front': np.zeros((2, 2, 3), np.uint8),
                        'wrist': np.zeros((2, 2, 3), np.uint8),
                        'state': np.full(8, i, np.float32)} for i in range(length)],
            'actions': {i: np.full(8, i + 1, np.float32) for i in range(30, length)},
            'instruction': 'pick two fruits', 'task': 'count', 'episode': 0,
            'grounded': {i: 'pick the fruit at <10, 20>' for i in range(length)},
            'slot_pixels': {'0': [10, 20], '1': [30, 40]}}


class Client:
    def __init__(self):
        self.calls = []
        self.batches = []

    def reset(self):
        self.frames = []
        self.draws = 0
        return {'reset_finished': True}

    def add_buffer(self, payload):
        ids = payload['state'][:, 0].astype(int).tolist()
        self.batches.append((ids, payload['exec_start_idx']))
        self.frames.extend(ids)

    def infer(self, obs):
        timestep = int(obs['observation/state'][0])
        assert self.frames == list(range(timestep + 1)), (timestep, self.frames)
        self.draws += 1
        self.calls.append((timestep, self.draws, obs['prompt'], list(self.frames)))
        return {'actions': np.full((20, 8), self.draws / 100, np.float32)}


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.context = Path(self.temp.name) / 'context.json'
        utils = types.ModuleType('utils')
        utils.pack_buffer = lambda images, states, start: {'images': np.stack(images)[:, None],
                                                         'state': np.stack(states), 'exec_start_idx': start}
        self.modules = patch.dict(sys.modules, {'utils': utils})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.scope = {'np': np, 'json': json, 'Path': Path, 're': re,
                      '_prompt': lambda r, arm, t: r['grounded'][t]}
        load_functions('open_loop.py', {'append_replay_history', 'reset_replay_history',
                                       '_replace_coord', 'evaluate_replay'}, self.scope)

    def test_partial_last_chunk_keeps_all_elapsed_frames(self):
        client = Client()
        result = self.scope['evaluate_replay'](client, replay(65), 'k0', self.context)
        self.assertEqual([c[0] for c in client.calls], [30, 46, 62])
        self.assertEqual(client.frames, list(range(63)))
        self.assertEqual([d['steps'] for d in result['details']], [16, 16, 3])
        self.assertEqual([b[1] for b in client.batches], [30, 0, 0])

    def test_long_prefix_chunks_never_omit_or_duplicate(self):
        client = Client()
        self.scope['reset_replay_history'](client, replay(150), 142)
        self.assertEqual(client.frames, list(range(143)))
        self.assertEqual([len(b[0]) for b in client.batches], [64, 64, 15])
        self.assertEqual([b[1] for b in client.batches], [30, 0, 0])

    def test_late_prompt_probe_preserves_future_rng_and_history(self):
        r = replay(81)
        r['grounded'][30] = 'place the fruit in the basket'
        baseline = self.scope['evaluate_replay'](Client(), r, 'sg', self.context, False)
        client = Client()
        probed = self.scope['evaluate_replay'](client, r, 'sg', self.context, True)
        self.assertEqual(probed['details'], baseline['details'])
        self.assertEqual(len(probed['sensitivity']), 3)
        self.assertTrue(all(s['history_frames'] == 47 for s in probed['sensitivity']))
        self.assertTrue(all(s['mean_abs_action_change'] == 0 for s in probed['sensitivity']))

    def test_failed_reset_stops_before_sending_history(self):
        client = Client()
        client.reset = lambda: {'reset_finished': False}
        with self.assertRaises(RuntimeError):
            self.scope['reset_replay_history'](client, replay(), 30)
        self.assertEqual(client.batches, [])

    def test_count_environment_matches_training_shield(self):
        calls, installs = [], []
        gym = types.ModuleType('gymnasium')
        gym.make = lambda env_id, **kw: calls.append((env_id, kw)) or 'env'
        package = types.ModuleType('fruit_picking')
        package.__path__ = []
        modules = {'gymnasium':gym, 'fruit_picking':package,
                   'fruit_picking.task_v2_env':types.ModuleType('fruit_picking.task_v2_env')}
        for module, label in [('count_shield_v2_buildfix','constructor'),('count_shield_r12_visual','false_bottom')]:
            value = types.ModuleType('fruit_picking.'+module)
            value.install = lambda label=label: installs.append(label)
            modules[value.__name__] = value
        scope = {}
        load_functions('eval_episode.py', {'make_env'}, scope)
        with patch.dict(sys.modules, modules):
            self.assertEqual(scope['make_env']('count'), ('env',2800))
            self.assertEqual(installs,['constructor','false_bottom'])
            self.assertEqual(calls[-1][0],'FruitPickCountShieldV2-v0')
            self.assertEqual(calls[-1][1]['count_shield'],'fixed_v2')
            self.assertEqual(scope['make_env']('occluded_ripe'), ('env',1300))
            self.assertEqual(calls[-1][0],'FruitPickTaskV2-v0')
            self.assertNotIn('count_shield',calls[-1][1])
            self.assertEqual(len(installs),2)

    def test_sensitivity_main_replays_full_prefix_per_variant_and_handles_hold(self):
        client = Client()
        r = replay()
        r['actions'] = {i: np.full(8, 142, np.float32) for i in range(142, 150)}
        package = types.ModuleType('openpi_client')
        package.websocket_client_policy = types.SimpleNamespace(MMEVLAWebsocketClientPolicy=lambda *a: client)
        scope = {**self.scope, 'argparse': __import__('argparse'), '_load_replay': lambda p: r,
                 'block_starts': lambda r: {'c': [142]},
                 'prompt_variants': lambda r, t: {'original': 'hold', 'type_swap': 'pick'}}
        load_functions('sensitivity_v2.py', {'main'}, scope)
        out = Path(self.temp.name) / 'results.json'
        with patch.dict(sys.modules, {'openpi_client': package}), patch.object(sys, 'argv',
             ['probe', '--port', '1', '--context', str(self.context), '--out', str(out)]), contextlib.redirect_stdout(io.StringIO()):
            scope['main']()
        records = json.loads(out.read_text())['records']
        self.assertEqual(len(records), 8)
        self.assertEqual(len(client.calls), 16)
        self.assertTrue(all(c[1] == 1 for c in client.calls))
        self.assertTrue(all(x['history_frames'] == 143 for x in records))
        self.assertTrue(all(x['changes_over_idle']['type_swap'] is None for x in records))
        self.assertEqual(json.loads(self.context.read_text())['memory'], 'uniform')


if __name__ == '__main__':
    unittest.main()

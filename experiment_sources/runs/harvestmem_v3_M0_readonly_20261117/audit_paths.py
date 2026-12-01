"""Static contracts and pure-function truth-bypass checks on training episode 0."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
OUT = ROOT/'runs/harvestmem_v3_M0_readonly_20261117'
VENDOR = Path('/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning')
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/harvestmem_v3')]
from oracle import _make_oracle
from fruit_picking.task_v2_spec import TaskV2Spec, count_outcome


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def functions_from(path, names, class_name=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name==class_name).body
    chosen = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in chosen} == set(names)
    namespace = {'Path': Path, 'json': json}
    exec(compile(ast.Module(body=chosen, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def main():
    service = functions_from(ROOT/'scripts/overnight_r12/serve.py', ['sampling_settings','model_input_settings','action_sampling_settings'])
    action = functions_from(ROOT/'src/memory_management/action_representation.py', ['load'])
    checkpoints = {'k0': VENDOR/'runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999',
                   'nm': ROOT/'runs/harvestmem_v3_S2_nm_20261111/nm/ckpt/mme_vla_suite/nm/11999'}
    contracts = {}
    for arm, ck in checkpoints.items():
        logfile = ROOT/f'runs/harvestmem_v3_S2{"_nm" if arm=="nm" else ""}_20261111/{arm}/logs/{arm}_12000.log'
        text = logfile.read_text()
        line = next(l for l in text.splitlines() if 'TrainConfig:' in l)
        for expected in ['use_history=True','discrete_state_input=False','num_workers=12','batch_size=64','seed=42']:
            assert expected in line
        norm_path = ck/'assets/robomme/norm_stats.json'
        train_norm_path = ROOT/'data/harvestmem_v3_dataset_20261110/assets/robomme/norm_stats.json'
        contracts[arm] = {'checkpoint': str(ck), 'formal_train_config_line': line,
                          'current_serve_uniform_sampling': service['sampling_settings'](ck),
                          'current_serve_model_input_override': service['model_input_settings'](ck),
                          'current_serve_action_noise': service['action_sampling_settings'](ck),
                          'action_representation': action['load'](ck),
                          'checkpoint_norm_stats': str(norm_path),
                          'norm_stats_sha256': hashlib.sha256(norm_path.read_bytes()).hexdigest(),
                          'normalization_matches_training_asset': json.loads(norm_path.read_text())==json.loads(train_norm_path.read_text()),
                          'model_input_summary': {'current_images':['front','wrist'], 'prompt':'original Count instruction with N; no oracle subgoal in K0/NM',
                                                  'discrete_state_input':False,'history_use_state_emb':False,
                                                  'history_views':1,'history_view':'front','memory_tokens':512,'tokens_per_frame':16,
                                                  'action_horizon':20,'r1_max_executed_chunk':16,
                                                  'state_caveat':'state remains present in tensors and delta-to-absolute output conversion; neural state-conditioning paths are disabled'}}
        assert contracts[arm]['normalization_matches_training_asset']
    save('input_contracts.json', contracts)

    base = ROOT/'data/harvestmem_v3_clean_20261110/rm75b_eg2/train/count'
    manifest = json.loads((base/'ep0_manifest.json').read_text())
    rows = [json.loads(l) for l in (base/manifest['gt']).read_text().splitlines()]
    t = manifest['own_release_events'][-1]['step']
    snapshot = rows[t]
    results = []
    for supplied_k in [manifest['N']-1, manifest['N']]:
        snap = copy.deepcopy(snapshot)
        snap['n_in_basket'] = supplied_k
        oracle = _make_oracle(manifest)
        eligible = oracle._eligible(snap)
        out = oracle._advance_after_place(snap)
        results.append({'supplied_k':supplied_k,'N':manifest['N'],'eligible_remaining':len(eligible),
                        'phase':out.phase,'target_slot':out.target_slot,'events':list(out.events),
                        'changed_field_only':'n_in_basket','snapshot_step':t})
    assert results[0]['phase']=='pick' and results[1]['phase']=='return'
    assert all(x['eligible_remaining']>0 for x in results)
    should = functions_from(ROOT/'scripts/harvestmem_v3/eval_episode.py', ['should_stop'], 'Episode')['should_stop']
    explicit = []
    for phase in ['pick','return']:
        dummy = SimpleNamespace(task='count', latest_oracle=SimpleNamespace(phase=phase),
                                u=SimpleNamespace(control_steps=t,layout=SimpleNamespace(n_pick=manifest['N']),
                                                  in_basket=lambda:np.ones(manifest['N'],bool)))
        for enforce in [False,True]:
            explicit.append({'oracle_phase':phase,'enforce_stop':enforce,'should_stop':should(dummy,None,enforce)})
    assert not any(x['should_stop'] for x in explicit if not x['enforce_stop'])
    spec = TaskV2Spec(version='v2',budget=2800)
    pause = [{'inside':k,'result':count_outcome(500,40,2,k,k,False,spec)} for k in [1,2]]
    assert pause[0]['result']['terminated'] and pause[0]['result']['fail']
    assert pause[1]['result']['success']
    save('truth_bypass_checks.json', {'source_episode':'train_clean Count episode 0 only',
                                     'no_environment_created':True,'no_rollout':True,
                                     'implicit_target_gate':results,'explicit_stop_gate':explicit,
                                     'native_finish_after_40_rest_frames':pause,
                                     'additional_paths':[
                                         'fruit.in_basket -> basket_confirmed -> place_ready -> target_selected -> action chunk break/planner',
                                         'n_in_basket -> no-target return_absorbing and return-state reopening',
                                         'fruit pos/present/attached/wind_detached -> target candidates and geometry planner',
                                         'oracle subgoal enters SG prompt only, not K0/NM prompt',
                                         'serve memory=ka reads GT-derived distance; uniform/none do not read trace distance']})
    print('input contracts and truth bypass assertions passed',flush=True)


if __name__=='__main__':
    main()

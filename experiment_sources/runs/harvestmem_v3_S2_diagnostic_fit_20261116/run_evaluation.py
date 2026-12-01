"""Bounded evaluation lane, cleaning up its own policy server on every exit."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
RUN = ROOT / 'runs/harvestmem_v3_S2_diagnostic_fit_20261116'
POLICY = ROOT.parent / 'acm_vla/vendor/robomme_policy_learning'
PY = str(ROOT.parent / 'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM = str(ROOT.parent / 'robomme_benchmark/.venv/bin/python')

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--label', required=True)
p.add_argument('--task', required=True)
p.add_argument('--gpu', required=True)
p.add_argument('--port', type=int, required=True)
p.add_argument('--diagnostics-only', action='store_true')
a = p.parse_args()
out = RUN / 'evaluation' / a.label / a.task
out.mkdir(parents=True, exist_ok=True)
context = out / 'context.json'
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': a.gpu, 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
       'OPENPI_DATA_HOME': str(ROOT.parent / 'acm_vla/cache/openpi'), 'PYTHONDONTWRITEBYTECODE': '1',
       'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
       'PYTHONPATH': f'{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3',
       'VK_ICD_FILENAMES': '/etc/vulkan/icd.d/nvidia_icd.json'}
server_env = {**env, 'E4B_PROBE_DIR': str(out / 'inference_audit')}
log = (out / 'server.log').open('w')
server = subprocess.Popen([PY, '-u', str(ROOT / 'scripts/overnight_r12/serve.py'), '--checkpoint', a.checkpoint,
    '--port', str(a.port), '--context', str(context)], cwd=POLICY, env=server_env,
    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(out / 'server_pid.json').write_text(json.dumps({'pid': server.pid, 'host': os.uname().nodename}))
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 600
    while True:
        if server.poll() is not None:
            raise RuntimeError('Policy server exited; inspect server.log')
        try:
            with opener.open(f'http://127.0.0.1:{a.port}/healthz', timeout=2) as response:
                if response.read() == b'OK\n': break
        except OSError:
            pass
        if time.monotonic() > deadline: raise TimeoutError('server startup')
        time.sleep(2)
    with (out / 'phase_probe.log').open('w') as f:
        subprocess.run([PY, '-u', str(RUN / 'phase_probe.py'), '--port', str(a.port), '--task', a.task,
            '--context', str(context), '--out', str(out / 'phase_probe.json')], cwd=ROOT, env=env,
            stdout=f, stderr=subprocess.STDOUT, timeout=1200, check=True)
    for split, episode in ([] if a.diagnostics_only else [('train', 0), ('train', 1), ('dev', 200)]):
        episode_out = out / f'{split}_{episode}'
        episode_out.mkdir(exist_ok=True)
        with (episode_out / 'client.log').open('w') as f:
            subprocess.run([SIM, '-u', str(ROOT / 'scripts/harvestmem_v3/eval_episode.py'),
                '--port', str(a.port), '--task', a.task, '--episode', str(episode), '--split', split,
                '--arm', 'k0', '--checkpoint', a.checkpoint, '--context', str(context), '--out', str(episode_out)],
                cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=1200, check=True)
        print((episode_out / 'result.json').read_text(), flush=True)
    for point in (('approach', 'return') if a.task == 'count' else ('approach',)):
        handoff_out = out / f'handoff_{point}'
        handoff_out.mkdir(exist_ok=True)
        with (handoff_out / 'client.log').open('w') as f:
            subprocess.run([SIM, '-u', str(RUN / 'handoff_probe.py'), '--port', str(a.port),
                '--task', a.task, '--point', point, '--context', str(context), '--out', str(handoff_out)],
                cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=900, check=True)
        print((handoff_out / 'result.json').read_text(), flush=True)
    (out / 'finished.json').write_text(json.dumps({'ok': True, 'checkpoint': a.checkpoint}))
finally:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try: server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
    log.close()

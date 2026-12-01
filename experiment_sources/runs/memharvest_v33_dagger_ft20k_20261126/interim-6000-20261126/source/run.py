"""Evaluate a retained 6k snapshot while the independent H800 training continues."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126')
SCOPE = ROOT / 'interim-6000-20261126'
sys.path.insert(0, str(ROOT / 'evaluation/source'))
from evaluate_after_training import SOURCE, VENDOR, CHILDREN, environment, health, start, wait_ready, cleanup, write


def state(status, **extra):
    write(SCOPE / 'pipeline.json', dict(status=status, time=datetime.now(timezone.utc).isoformat(), **extra))


def check_sources():
    for name, digest in json.loads((SCOPE / 'evaluation-source-sha256.json').read_text()).items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest, name


def main():
    lock = (SCOPE / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        check_sources()
        gpu_text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
        memory = {int(i): int(m) for i, m in (line.split(',') for line in gpu_text.splitlines())}
        assert all(memory[gpu] < 128 for gpu in (5, 6)), memory
        for port in (23857, 23858):
            with socket.socket() as sock:
                assert sock.connect_ex(('127.0.0.1', port)) != 0, port
        assert health(23851)['status'] == 'ok'
        env = environment()
        expected = SCOPE / 'checkpoint/6000'
        assert (SCOPE / 'assets/norm_stats.json').read_bytes() == (ROOT / 'train/assets/norm_stats.json').read_bytes()
        state('STARTING_SERVICES', checkpoint=str(expected))
        vlm = start(['/usr/bin/python3', '-P', str(SOURCE / 'vlm_service.py')], env | {'CUDA_VISIBLE_DEVICES': '5'}, SCOPE / 'vlm.log')
        policy_env = env | dict(CUDA_VISIBLE_DEVICES='6', JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_MEM_FRACTION='.70',
            PYTHONPATH=f'{VENDOR}/src:{VENDOR}/packages/openpi-client/src',
            OPENPI_DATA_HOME='/media/fulei/fuleivla/acm_vla/cache/openpi', HF_HUB_OFFLINE='1')
        policy = start([str(VENDOR / '.venv/bin/python'), '-u', str(SOURCE / 'runtime/pi05_policy.py'), 'serve',
            '--checkpoint', str(expected), '--assets', str(SCOPE / 'assets'),
            '--compilation-cache', str(ROOT / 'evaluation/jax_cache'), '--host', '127.0.0.1', '--port', '23857'],
            policy_env, SCOPE / 'policy.log')
        write(SCOPE / 'services.json', [{'pid': p.pid} for p in CHILDREN])
        wait_ready(policy, 23857)
        wait_ready(vlm, 23858)
        assert health(23857)['checkpoint'] == str(expected)
        workers = []
        for worker in range(4):
            args = ['/usr/bin/python3', '-P', str(SOURCE / 'evaluate.py'), '--root', str(SCOPE),
                    '--checkpoint', '6000', '--expected-checkpoint', str(expected), '--policy-url', 'http://127.0.0.1:23857',
                    '--workers', '4', '--worker', str(worker)]
            workers.append(start(args, env, SCOPE / f'worker-{worker}.log'))
        write(SCOPE / 'processes.json', [{'pid': p.pid} for p in CHILDREN])
        deadline = time.monotonic() + 4 * 3600
        while any(p.poll() is None for p in workers):
            assert all(p.poll() in (None, 0) for p in workers), 'Evaluation worker failed'
            assert time.monotonic() < deadline, 'Evaluation deadline exceeded'
            rows = [json.loads(p.read_text()) for p in (SCOPE / '6000').glob('*/result.json')]
            state('EVALUATING', completed=len(rows), success=sum(r['strict_success'] for r in rows),
                  target_detached=sum(r['target_detached'] for r in rows),
                  target_in_basket=sum(r['target_in_basket'] for r in rows))
            time.sleep(10)
        assert all(p.returncode == 0 for p in workers)
        check_sources()
        subprocess.run(['/usr/bin/python3', str(SCOPE / 'source/summarize.py')], check=True)
        state('COMPLETED', report=str(SCOPE / 'comparison.json'))
    except BaseException as error:
        state('FAILED', error=repr(error))
        raise
    finally:
        cleanup()
        write(SCOPE / 'cleanup.json', dict(temporary_pids=[p.pid for p in CHILDREN], all_children_exited=all(p.poll() is not None for p in CHILDREN)))


if __name__ == '__main__':
    main()

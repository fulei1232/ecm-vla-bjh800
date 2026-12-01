"""Evaluate a retained 6k snapshot while the independent H800 training continues."""
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126')
BASE = ROOT.parent / 'memharvest_v33_harness_recovery_20261126'
SCOPE = BASE / 'all'
SNAPSHOT = ROOT / 'train'
sys.path.insert(0, str(ROOT / 'evaluation/source'))
from evaluate_after_training import VENDOR, CHILDREN, environment, health, start, wait_ready, cleanup, write
SOURCE = BASE / 'after-training-source'


def state(status, **extra):
    write(SCOPE / 'pipeline.json', dict(status=status, time=datetime.now(timezone.utc).isoformat(), **extra))


def check_sources():
    for name, digest in json.loads((SCOPE / 'source-sha256.json').read_text()).items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest, name


def main(args):
    lock = (SCOPE / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        check_sources()
        deadline = time.monotonic() + 600
        while True:
            gpu_text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
            memory = {int(i): int(m) for i, m in (line.split(',') for line in gpu_text.splitlines())}
            if all(memory[gpu] < 128 for gpu in (5, 6)):
                break
            assert time.monotonic() < deadline, memory
            state('WAITING_FOR_EVALUATION_GPUS', memory_mib=memory)
            time.sleep(5)
        for port in (23857, 23858):
            with socket.socket() as sock:
                assert sock.connect_ex(('127.0.0.1', port)) != 0, port
        assert health(23851)['status'] == 'ok'
        env = environment()
        env['PYTHONPATH'] = str(SOURCE) + ':' + str(SOURCE/'runtime') + ':' + env['PYTHONPATH']
        expected = SNAPSHOT / 'checkpoints/20000'
        assert (SNAPSHOT / 'assets/norm_stats.json').read_bytes() == (ROOT.parent / 'memharvest_v33_pi05_20261124/formal-h800/assets/norm_stats.json').read_bytes()
        state('STARTING_SERVICES', checkpoint=str(expected))
        vlm = start(['/usr/bin/python3', '-P', str(SOURCE / 'vlm_service.py')], env | {'CUDA_VISIBLE_DEVICES': '5'}, SCOPE / 'vlm.log')
        policy_env = env | dict(CUDA_VISIBLE_DEVICES='6', JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_MEM_FRACTION='.70',
            PYTHONPATH=f'{VENDOR}/src:{VENDOR}/packages/openpi-client/src',
            OPENPI_DATA_HOME='/media/fulei/fuleivla/acm_vla/cache/openpi', HF_HUB_OFFLINE='1')
        policy = start([str(VENDOR / '.venv/bin/python'), '-u', str(SOURCE / 'runtime/pi05_policy.py'), 'serve',
            '--checkpoint', str(expected), '--assets', str(SNAPSHOT / 'assets'),
            '--compilation-cache', str(ROOT / 'evaluation/jax_cache'), '--host', '127.0.0.1', '--port', '23857'],
            policy_env, SCOPE / 'policy.log')
        write(SCOPE / 'services.json', [{'pid': p.pid} for p in CHILDREN])
        wait_ready(policy, 23857)
        wait_ready(vlm, 23858)
        assert health(23857)['checkpoint'] == str(expected)
        workers = []
        for worker in range(len(args.cases) if args.cases else 4):
            command = ['/usr/bin/python3', '-P', str(SOURCE / 'evaluate.py'), '--root', str(SCOPE),
                    '--checkpoint', '20000', '--expected-checkpoint', str(expected), '--policy-url', 'http://127.0.0.1:23857',
                    '--workers', '1' if args.cases else '4', '--worker', '0' if args.cases else str(worker)]
            if args.cases:
                command += ['--case-id', args.cases[worker]]
            command += ['--disable'] + args.disable
            workers.append(start(command, env, SCOPE / f'worker-{worker}.log'))
        write(SCOPE / 'processes.json', [{'pid': p.pid} for p in CHILDREN])
        deadline = time.monotonic() + 4 * 3600
        while any(p.poll() is None for p in workers):
            assert all(p.poll() in (None, 0) for p in workers), 'Evaluation worker failed'
            assert time.monotonic() < deadline, 'Evaluation deadline exceeded'
            rows = [json.loads(p.read_text()) for p in (SCOPE / '20000').glob('*/result.json')]
            state('EVALUATING', completed=len(rows), success=sum(r['strict_success'] for r in rows),
                  target_detached=sum(r['target_detached'] for r in rows),
                  target_in_basket=sum(r['target_in_basket'] for r in rows))
            time.sleep(10)
        assert all(p.returncode == 0 for p in workers)
        check_sources()
        subprocess.run(['/usr/bin/python3', str(SOURCE / 'summarize.py'), str(SCOPE)], check=True)
        state('COMPLETED', report=str(SCOPE / 'comparison.json'))
    except BaseException as error:
        state('FAILED', error=repr(error))
        raise
    finally:
        cleanup()
        write(SCOPE / 'cleanup.json', dict(temporary_pids=[p.pid for p in CHILDREN], all_children_exited=all(p.poll() is not None for p in CHILDREN)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='all')
    parser.add_argument('--cases', nargs='*')
    parser.add_argument('--disable', nargs='*', default=[])
    args = parser.parse_args()
    SCOPE = BASE / args.name
    SCOPE.mkdir(exist_ok=False)
    (SCOPE/'plan.json').write_bytes((ROOT/'evaluation/plan.json').read_bytes())
    write(SCOPE/'source-sha256.json', {str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE.rglob('*.py'))})
    main(args)

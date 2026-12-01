"""Wait for committed training, then run the frozen all-VLA test and comparison."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

REPO = Path('/media/fulei/fuleivla/ecm_vla')
ROOT = REPO / 'runs/memharvest_v33_dagger_ft20k_20261126'
SOURCE = ROOT / 'evaluation/source'
FORMAL = REPO / 'runs/memharvest_v33_pi05_20261124'
VENDOR = Path('/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning')
CHILDREN = []


def write(path, payload):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def health(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f'http://127.0.0.1:{port}/health', timeout=10) as response:
        return json.load(response)


def environment():
    env = os.environ.copy()
    env.update(PYTHONPATH=':'.join(map(str, [SOURCE, SOURCE / 'runtime',
        REPO / 'runs/memharvest_v33_collection_v2_20261124/source', REPO / 'harvest_agent/v33',
        REPO / 'cache/memharvest_v33/simulation/mujoco_orchard', REPO / 'cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages'])),
        MUJOCO_GL='egl', MUJOCO_EGL_DEVICE_ID='5', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1', NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
        http_proxy='http://192.168.32.28:18000', https_proxy='http://192.168.32.28:18000')
    return env


def start(command, env, log):
    with log.open('ab') as stream:
        child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, start_new_session=True)
    CHILDREN.append(child)
    return child


def wait_ready(child, port, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert child.poll() is None, f'Service on {port} exited {child.returncode}'
        try:
            if health(port)['status'] == 'ok':
                return
        except (OSError, ValueError):
            pass
        time.sleep(5)
    raise TimeoutError(f'Service on {port} did not become ready')


def cleanup():
    for child in reversed(CHILDREN):
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
    for child in reversed(CHILDREN):
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)


def main(preflight):
    scope = ROOT / ('preflight' if preflight else 'evaluation')
    scope.mkdir(exist_ok=True)
    status_file = scope / 'pipeline.json'
    def status(name, **extra):
        write(status_file, dict(status=name, updated_at=datetime.now(timezone.utc).isoformat(), **extra))
    lock = (scope / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if not preflight:
            deadline = time.monotonic() + 24 * 3600
            while True:
                training = json.loads((ROOT / 'training-state.json').read_text())
                assert training['status'] != 'TRAINING_FAILED', training
                if training['status'] == 'TRAINING_COMPLETED':
                    break
                assert time.monotonic() < deadline, 'Training completion deadline exceeded'
                status('WAITING_FOR_TRAINING', training=training)
                time.sleep(30)
            assert json.loads((ROOT / 'train/completed.json').read_text())['steps'] == 20000
            assert json.loads((ROOT / 'train/last-checkpoint.json').read_text())['step'] == 20000
            assert (ROOT / 'train/assets/norm_stats.json').read_bytes() == (FORMAL / 'formal-h800/assets/norm_stats.json').read_bytes()
        for name, digest in json.loads((ROOT / 'evaluation/evaluation-source-sha256.json').read_text()).items():
            assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest, name
        deadline = time.monotonic() + 6 * 3600
        while True:
            gpu_text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
            memory = {int(i): int(m) for i, m in (line.split(',') for line in gpu_text.splitlines())}
            required = (5,) if preflight else (5, 6)
            if all(memory[gpu] < 128 for gpu in required):
                break
            assert time.monotonic() < deadline, 'Evaluation GPUs remained busy'
            status('WAITING_FOR_EVALUATION_GPUS', memory_mib=memory)
            time.sleep(30)
        for port in ((23858,) if preflight else (23857, 23858)):
            with socket.socket() as sock:
                assert sock.connect_ex(('127.0.0.1', port)) != 0, f'Port already occupied: {port}'
        assert health(23851)['status'] == 'ok'
        env = environment()
        status('STARTING_SERVICES')
        vlm = start(['/usr/bin/python3', '-P', str(SOURCE / 'vlm_service.py')], env | {'CUDA_VISIBLE_DEVICES': '5'}, scope / 'vlm.log')
        if preflight:
            expected = FORMAL / 'formal-h800/checkpoints/20000'
            port = 23850
        else:
            expected = ROOT / 'train/checkpoints/20000'
            port = 23857
            policy_env = env | dict(CUDA_VISIBLE_DEVICES='6', JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_MEM_FRACTION='.70',
                PYTHONPATH=f'{VENDOR}/src:{VENDOR}/packages/openpi-client/src',
                OPENPI_DATA_HOME='/media/fulei/fuleivla/acm_vla/cache/openpi', HF_HUB_OFFLINE='1')
            policy = start([str(VENDOR / '.venv/bin/python'), '-u', str(SOURCE / 'runtime/pi05_policy.py'), 'serve',
                '--checkpoint', str(expected), '--assets', str(ROOT / 'train/assets'),
                '--compilation-cache', str(scope / 'jax_cache'), '--host', '127.0.0.1', '--port', str(port)], policy_env, scope / 'policy.log')
            wait_ready(policy, port)
        wait_ready(vlm, 23858)
        assert health(port)['checkpoint'] == str(expected)
        workers = []
        for worker in range(1 if preflight else 4):
            args = ['/usr/bin/python3', '-P', str(SOURCE / 'evaluate.py'), '--root', str(scope),
                    '--checkpoint', '20000', '--expected-checkpoint', str(expected), '--policy-url', f'http://127.0.0.1:{port}',
                    '--workers', '1' if preflight else '4', '--worker', str(worker)]
            if preflight:
                args += ['--case-id', 'Apple_001-050mm']
            workers.append(start(args, env, scope / f'worker-{worker}.log'))
        write(scope / 'processes.json', [{'pid': p.pid} for p in CHILDREN])
        deadline = time.monotonic() + 4 * 3600
        while any(p.poll() is None for p in workers):
            assert all(p.poll() in (None, 0) for p in workers), 'Evaluation worker failed'
            assert time.monotonic() < deadline, 'Evaluation deadline exceeded'
            status('EVALUATING', completed_cases=len(list((scope / '20000').glob('*/result.json'))))
            time.sleep(10)
        assert all(p.returncode == 0 for p in workers)
        if preflight:
            case = 'Apple_001-050mm'
            baseline = json.loads((FORMAL / 'harness-generalization-20261126/20000' / case / 'result.json').read_text())
            current = json.loads((scope / '20000' / case / 'result.json').read_text())
            assert current['policy_calls_are_S_or_R'] and current['vlm_calls']
            assert current['dispatch_inputs'][0] == baseline['dispatch_inputs'][0]
            for key in ('strict_success', 'target_detached', 'wrong_pick', 'returned_open'):
                assert current[key] == baseline[key], key
            status('PREFLIGHT_PASSED', case=case, baseline_inputs_and_outcome_match=True)
        else:
            status('SUMMARIZING')
            subprocess.run(['/usr/bin/python3', str(SOURCE / 'finalize.py')], check=True)
            status('COMPLETED', report=str(ROOT / 'comparison.json'))
    except BaseException as error:
        status('FAILED', error=repr(error))
        raise
    finally:
        cleanup()
        write(scope / 'cleanup.json', dict(temporary_pids=[p.pid for p in CHILDREN], all_children_exited=all(p.poll() is not None for p in CHILDREN)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    main(parser.parse_args().preflight)

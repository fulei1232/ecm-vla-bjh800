"""Launch isolated policy evaluation with observable GPU allocation and provenance."""
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import time

ROOT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126')
BASE = ROOT.parent / 'memharvest_v33_harness_recovery_20261126'
SCOPE = BASE / 'all'
SNAPSHOT = ROOT / 'interim-6000-20261126'
sys.path.insert(0, str(ROOT / 'evaluation/source'))
from evaluate_after_training import VENDOR, CHILDREN, environment, health, start, wait_ready, cleanup, write
SOURCE = Path(__file__).resolve().parent
from replica_validation import validate_replicas
SELECTED_GPUS = {}
CF_FLAGS = ('cf_eta_zero', 'cf_force_write', 'cf_shuffle_w')


def state(status, **extra):
    write(SCOPE / 'pipeline.json', dict(status=status, time=datetime.now(timezone.utc).isoformat(), **SELECTED_GPUS, **extra))



def select_gpus(memory, vlm_gpu='auto', policy_gpu='auto'):
    """Find a feasible pair, in policy-first preference order; never use protected GPUs."""
    policy_order = (6, 3, 5) if policy_gpu == 'auto' else (int(policy_gpu),)
    vlm_order = (3, 5, 6) if vlm_gpu == 'auto' else (int(vlm_gpu),)
    if any(g not in (3, 5, 6) for g in (*policy_order, *vlm_order)):
        raise ValueError('Only GPUs 3, 5, 6 are permitted')
    for policy in policy_order:
        if memory.get(policy, 0) < 34000:
            continue
        for vlm in vlm_order:
            if vlm != policy and memory.get(vlm, 0) >= 18000:
                return vlm, policy
    return None


def wait_for_gpus(args, timeout=600):
    deadline = time.monotonic() + timeout
    while True:
        gpu_text = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        memory = {int(i): int(m) for i, m in (line.split(',') for line in gpu_text.splitlines())}
        pair = select_gpus(memory, args.vlm_gpu, args.policy_gpu)
        if pair is not None:
            return pair
        if time.monotonic() >= deadline:
            raise TimeoutError(f'No feasible evaluation GPU pair: free MiB={memory}')
        state('WAITING_FOR_EVALUATION_GPUS', memory_free_mib=memory)
        time.sleep(5)

def check_sources():
    for name, digest in json.loads((SCOPE / 'source-sha256.json').read_text()).items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest, name


def policy_command(args, checkpoint_dir, assets_dir):
    script = SOURCE / 'runtime/pi05_policy.py'
    if args.policy_mode in ('geo_ph', 'ph_only'):
        script = ROOT.parent / 'memharvest_v33_geo_ph_pi05_20261127/source/pi05_geo_policy.py'
    command = [str(VENDOR / '.venv/bin/python'), '-u', str(script), 'serve',
        '--checkpoint', str(checkpoint_dir), '--assets', str(assets_dir),
        '--compilation-cache', str(SCOPE / 'jax_cache'), '--host', '127.0.0.1', '--port', '23857']
    if args.policy_mode in ('physttt', 'rel_only', 'physttt_nogate', 'seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
        command += ['--policy-mode', args.policy_mode, '--geo-stats', str(args.geo_stats or assets_dir / 'geo_stats.json')]
    elif args.policy_mode in ('geo_ph', 'ph_only'):
        if args.geo_stats is not None:
            command += ['--geo-stats', str(args.geo_stats)]
        if args.policy_mode == 'ph_only':
            command += ['--no-geo-adarms']
    command += ['--' + flag.replace('_', '-') for flag in CF_FLAGS if getattr(args, flag, False)]
    return command


def evaluation_command(args, worker, expected):
    command = ['/usr/bin/python3', '-P', str(SOURCE / 'evaluate.py'), '--root', str(SCOPE),
            '--checkpoint', str(args.checkpoint_step), '--expected-checkpoint', str(expected), '--policy-url', f'http://127.0.0.1:{23857 if worker < 4 else 23860}',
            '--workers', '1' if args.cases else '8', '--worker', '0' if args.cases else str(worker)]
    if args.cases:
        command += ['--case-id', args.cases[worker]]
    command += ['--disable'] + args.disable + ['--isolation-mode', args.isolation_mode]
    command += ['--depth-noise-mm', str(args.depth_noise_mm)]
    if getattr(args, 'neural_close_guard', False):
        command += ['--neural-close-guard']
    command += ['--' + flag.replace('_', '-') for flag in ('pure_vla', 'dump_trace') if getattr(args, flag, False)]
    if getattr(args, 'isolated_sam3', False):
        command += ['--sam-url', 'http://127.0.0.1:23859']
    return command


def main(args):
    lock = (SCOPE / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        check_sources()
        vlm_gpu, policy_gpu = wait_for_gpus(args)
        SELECTED_GPUS.update(vlm_gpu=vlm_gpu, policy_gpu=policy_gpu, replica_gpu=5, workers=8)
        assert (vlm_gpu, policy_gpu) == (3, 6), (vlm_gpu, policy_gpu)
        assert not args.cf_shuffle_w, 'Cross-case donor shuffling must not be split between independent replicas'
        free = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(row.split(',')[0]): int(row.split(',')[1]) for row in free.splitlines()}
        assert free[5] >= 29500, f'Insufficient free memory for replica on GPU 5: {free[5]} MiB'
        print(f'GPU_SELECTED vlm={vlm_gpu} policy={policy_gpu}', flush=True)
        for port in ((23857, 23858, 23859, 23860) if args.isolated_sam3 else (23857, 23858, 23860)):
            with socket.socket() as sock:
                assert sock.connect_ex(('127.0.0.1', port)) != 0, port
        if not args.isolated_sam3:
            assert health(23851)['status'] == 'ok'
        os.chdir(BASE)
        env = environment()
        # Keep every runtime write inside the evaluation scope, including library caches.
        for key, folder in dict(TMPDIR='tmp', XDG_CACHE_HOME='cache', TORCH_HOME='cache/torch',
                                TRITON_CACHE_DIR='cache/triton', VLLM_CACHE_ROOT='cache/vllm',
                                NUMBA_CACHE_DIR='cache/numba', CUDA_CACHE_PATH='cache/cuda',
                                MPLCONFIGDIR='cache/matplotlib', HF_HOME='cache/huggingface',
                                XDG_CONFIG_HOME='cache/config', VLLM_CONFIG_ROOT='cache/vllm-config',
                                TORCHINDUCTOR_CACHE_DIR='cache/torchinductor').items():
            path = SCOPE / folder
            path.mkdir(parents=True, exist_ok=True)
            env[key] = str(path)
        (SOURCE / '.m1-tmp').mkdir(exist_ok=True)
        # Unix socket names have a 108-byte limit; this /proc alias still writes only in SOURCE.
        env.update(TMPDIR='/proc/self/cwd/source-v3/.m1-tmp',
                   VLLM_RPC_BASE_PATH='/proc/self/cwd/source-v3/.m1-tmp')
        env.update(CUDA_VISIBLE_DEVICES=str(vlm_gpu), MUJOCO_EGL_DEVICE_ID=str(vlm_gpu),
                   PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
        env['PYTHONPATH'] = str(SOURCE) + ':' + str(SOURCE/'runtime') + ':' + env['PYTHONPATH']
        expected = args.checkpoint_dir or (SNAPSHOT / 'checkpoint/6000')
        assets_dir = args.assets_dir or (SNAPSHOT / 'assets')
        assert (assets_dir / 'norm_stats.json').is_file(), assets_dir
        state('STARTING_SERVICES', checkpoint=str(expected))
        vlm = start(['/usr/bin/python3', '-P', str(SOURCE / 'vlm_service.py')], env | {'CUDA_VISIBLE_DEVICES': str(vlm_gpu)}, SCOPE / 'vlm.log')
        tokenizer = SCOPE / 'cache/openpi/big_vision/paligemma_tokenizer.model'
        tokenizer.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile('/media/fulei/fuleivla/acm_vla/cache/openpi/big_vision/paligemma_tokenizer.model', tokenizer)
        policy_env = env | dict(CUDA_VISIBLE_DEVICES=str(policy_gpu), JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_MEM_FRACTION='.70',
            PYTHONPATH=f'{VENDOR}/src:{VENDOR}/packages/openpi-client/src',
            OPENPI_DATA_HOME=str(SCOPE / 'cache/openpi'), HF_HUB_OFFLINE='1')
        if args.isolated_sam3:
            repo = BASE.parents[1]
            sam_sources = sorted((repo / 'cache/memharvest_v33/sam3-runtime').glob('source-*/sam3'))
            if len(sam_sources) != 1:
                raise RuntimeError(f'Expected one installed SAM3 source, found {sam_sources}')
            sam_env = env | {'PYTHONPATH': str(sam_sources[0].parent) + ':' + env['PYTHONPATH']}
            sam = start([str(repo / 'cache/memharvest_v33/sam3-runtime/venv/bin/python'), '-u',
                         str(SOURCE / 'runtime/online_perception.py'), 'serve-sam3',
                         '--weights', str(repo / 'cache/memharvest_v33/weights/SAM3-Fingsinz/sam3.pt'),
                         '--host', '127.0.0.1', '--port', '23859'],
                        sam_env, SCOPE / 'sam3.log')
        policy_cmd = policy_command(args, expected, assets_dir)
        policy = start(policy_cmd, policy_env, SCOPE / 'policy.log')
        replica_cmd = policy_cmd.copy()
        replica_cmd[replica_cmd.index('--port') + 1] = '23860'
        replica_cmd[replica_cmd.index('--compilation-cache') + 1] = str(SCOPE/'jax_cache_replica5')
        replica_env = policy_env | dict(CUDA_VISIBLE_DEVICES='5', XLA_PYTHON_CLIENT_MEM_FRACTION='.65')
        replica = start(replica_cmd, replica_env, SCOPE/'policy-replica5.log')
        write(SCOPE / 'services.json', [{'pid': p.pid} for p in CHILDREN])
        if args.isolated_sam3:
            wait_ready(sam, 23859)
        wait_ready(policy, 23857)
        wait_ready(replica, 23860)
        wait_ready(vlm, 23858)
        print(f'SERVICES_READY vlm=23858 policy=23857 sam={23859 if args.isolated_sam3 else 23851}', flush=True)
        assert health(23857)['checkpoint'] == str(expected)
        state('VALIDATING_REPLICAS', checkpoint=str(expected))
        validate_replicas(SCOPE, expected)
        print('REPLICA_EQUIVALENCE_PASSED GPUs=6,5 fixed_inputs=3 repeats=2', flush=True)
        write(SCOPE/'worker-assignment.json', [dict(worker=w, workers=8, policy_gpu=6 if w < 4 else 5, policy_port=23857 if w < 4 else 23860, case_ids=[case['id'] for i, case in enumerate(json.loads((SCOPE/'plan.json').read_text())) if i % 8 == w]) for w in range(8)])
        workers = []
        for worker in range(len(args.cases) if args.cases else 8):
            workers.append(start(evaluation_command(args, worker, expected), env, SCOPE / f'worker-{worker}.log'))
        write(SCOPE / 'processes.json', [{'pid': p.pid} for p in CHILDREN])
        print('EVALUATING workers started', flush=True)
        deadline = time.monotonic() + 4 * 3600
        while any(p.poll() is None for p in workers):
            assert all(p.poll() in (None, 0) for p in workers), 'Evaluation worker failed'
            assert time.monotonic() < deadline, 'Evaluation deadline exceeded'
            rows = [json.loads(p.read_text()) for p in (SCOPE / str(args.checkpoint_step)).glob('*/result.json')]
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='all')
    parser.add_argument('--cases', nargs='*')
    parser.add_argument('--disable', nargs='*', default=[])
    parser.add_argument('--checkpoint-dir', type=Path, default=None)
    parser.add_argument('--assets-dir', type=Path, default=None)
    parser.add_argument('--checkpoint-step', type=int, default=6000)
    parser.add_argument('--plan', type=Path, default=None)
    parser.add_argument('--isolation-mode', default='depth_aware', choices=('depth_aware', 'flat_2d', 'none'))
    parser.add_argument('--policy-mode', default='vanilla', choices=('vanilla', 'geo_ph', 'ph_only', 'physttt', 'rel_only', 'physttt_nogate', 'seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3'))
    parser.add_argument('--vlm-gpu', default='auto', choices=('auto', '3', '5', '6'))
    parser.add_argument('--policy-gpu', default='auto', choices=('auto', '3', '5', '6'))
    parser.add_argument('--isolated-sam3', action='store_true')
    parser.add_argument('--pure-vla', action='store_true')
    parser.add_argument('--dump-trace', action='store_true')
    for flag in CF_FLAGS:
        parser.add_argument('--' + flag.replace('_', '-'), action='store_true')
    parser.add_argument('--neural-close-guard', action='store_true', help='Use A6 p_safe_close >= 0.5 for close acceptance')
    parser.add_argument('--geo-stats', type=Path, default=None)
    parser.add_argument('--depth-noise-mm', type=float, default=0.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.depth_noise_mm) or args.depth_noise_mm < 0.0:
        parser.error('--depth-noise-mm must be finite and non-negative')
    if args.neural_close_guard and args.policy_mode not in ('seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
        parser.error('--neural-close-guard requires --policy-mode seq_physttt')
    if args.vlm_gpu != 'auto' and args.vlm_gpu == args.policy_gpu:
        parser.error('VLM and policy must use different GPUs')
    if any(getattr(args, flag) for flag in CF_FLAGS) and args.policy_mode not in ('physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
        parser.error('Counterfactuals require physttt or seq_physttt_v2')
    if args.pure_vla and args.neural_close_guard:
        parser.error('--pure-vla cannot enable a close guard')
    return args


if __name__ == '__main__':
    args = parse_args()
    SCOPE = BASE / args.name
    SCOPE.mkdir(exist_ok=False)
    (SCOPE/'plan.json').write_bytes((args.plan or (SNAPSHOT/'plan.json')).read_bytes())
    write(SCOPE/'source-sha256.json', {str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted([*SOURCE.glob('*.py'), *(SOURCE/'runtime').rglob('*.py'), *(SOURCE/'tests').glob('*.py')])})
    main(args)

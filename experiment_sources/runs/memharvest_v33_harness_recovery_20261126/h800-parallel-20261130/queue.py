from pathlib import Path
import datetime
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126/h800-parallel-20261130')
BASE = ROOT.parent
HOST = sys.argv[1]
CONFIG = json.loads((ROOT / (HOST + '.json')).read_text())
STATUS = ROOT / (HOST + '-status.json')
SOURCE = Path(CONFIG.get('source_path', str(ROOT / 'source')))
EVAL_PYTHON = CONFIG.get('eval_python', '/usr/bin/python3')
PLANS = {'0': BASE / 'plans/plan_0mm_9.json', '18': BASE.parent / 'memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json', '54': BASE / 'plans/plan_ood_54.json'}


def write(status, **extra):
    payload = dict(host=HOST, status=status, time=datetime.datetime.now().isoformat(), supervisor_pid=os.getpid(), **extra)
    temporary = STATUS.with_suffix('.pending')
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(STATUS)


def command(job):
    model = BASE.parent / job['model'] / job['folder']
    args = [EVAL_PYTHON, '-B', '-u', str(SOURCE / 'run.py'), '--name', 'h800-parallel-20261130/evaluations/' + job['name'], '--plan', str(PLANS[job['plan_kind']]), '--checkpoint-dir', str(model / 'checkpoints/20000'), '--assets-dir', str(model / 'assets'), '--checkpoint-step', '20000', '--policy-mode', job['mode'], '--isolation-mode', job['isolation'], '--vlm-gpu', '1', '--policy-gpu', '0', '--perception-gpu', str(CONFIG['perception_gpu']), '--isolated-sam3']
    if job['mode'] not in ('vanilla', 'ph_only'):
        args += ['--geo-stats', str(model / 'assets/geo_stats.json')]
    if job['disable']:
        args += ['--disable'] + job['disable'].split()
    if float(job['noise']):
        args += ['--depth-noise-mm', job['noise']]
    if job['pure'] == 'true':
        args += ['--pure-vla']
    return args


def check():
    spec = importlib.util.spec_from_file_location('isolated_runner', SOURCE / 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.select_gpus({0: 80000, 1: 80000}, '1', '0') == (1, 0)
    for job in CONFIG['jobs']:
        args = module.parse_args(command(job)[4:])
        assert args.perception_gpu == CONFIG['perception_gpu']
        assert args.plan.is_file() and (args.checkpoint_dir / 'params').is_dir()
        assert args.isolated_sam3 and args.policy_gpu == '0' and args.vlm_gpu == '1'
    print('CHECK_PASSED', HOST, len(CONFIG['jobs']), flush=True)


def main():
    if '--check' not in sys.argv and (ROOT/'fairness-hold.json').exists():
        raise RuntimeError('H800 formal evaluation held: see fairness-hold.json; establish a common hardware protocol before resuming')
    check()
    if '--check' in sys.argv:
        return
    finished = []
    try:
        if CONFIG.get('wait_for_benchmark'):
            result = Path(CONFIG['wait_for_benchmark'])
            write('WAITING_FOR_BENCHMARK')
            while not result.exists():
                time.sleep(5)
            assert json.loads(result.read_text())['exit_code'] == 0, 'Benchmark failed; inspect before continuing'
        for job in CONFIG['jobs']:
            name = job['name']
            report = ROOT / 'evaluations' / name / 'comparison.json'
            assert not report.parent.exists(), report.parent
            args = command(job)
            start = time.monotonic()
            with (ROOT / (name + '.log')).open('w', buffering=1) as log:
                child_env = os.environ.copy()
                child_env['MEMHARVEST_EVAL_PYTHON'] = EVAL_PYTHON
                child = subprocess.Popen(args, env=child_env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                write('RUNNING', job=name, child_pid=child.pid, completed=finished, command=args)
                rc = child.wait()
            assert rc == 0, (name, rc)
            data = json.loads(report.read_text())
            assert data['status'] == 'COMPLETED'
            assert data['candidate']['n'] == len(json.loads(PLANS[job['plan_kind']].read_text()))
            finished.append(dict(name=name, elapsed_s=round(time.monotonic()-start, 3), result=data['candidate']))
        write('COMPLETED', completed=finished)
    except BaseException as error:
        write('FAILED', error=repr(error), completed=finished)
        raise


if __name__ == '__main__':
    main()

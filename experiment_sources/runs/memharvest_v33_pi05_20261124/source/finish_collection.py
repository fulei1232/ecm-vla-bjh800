"""Resume the outstanding formal episode IDs on idle GPUs using the frozen collector."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from formal_collection import collect, plan_jobs


def metadata_counts(raw, planned):
    completed = set()
    for marker in raw.glob('*.json'):
        row = json.loads(marker.read_text())
        job = planned[marker.stem]
        if not row['success'] or any(row[key] != value for key, value in job.items()):
            raise RuntimeError(f'Unexpected metadata in {marker}')
        if marker.with_suffix('.npz').stat().st_size != row['bytes']:
            raise RuntimeError(f'Unexpected archive length for {marker.stem}')
        completed.add(marker.stem)
    return completed


def retire_launcher(pid, repo, run, raw):
    expected = ['bash', str(run / 'launch.sh'), str(repo), str(run), str(raw)]
    old_args = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    pgid = os.getpgid(pid)
    if expected != old_args or pgid == os.getpgrp():
        raise RuntimeError('Could not identify the exclusive old collection process group')
    group = subprocess.check_output(['ps', '-g', str(pgid), '-o', 'args='], text=True).splitlines()
    if not group or any(str(run / 'launch.sh') not in item and str(run / 'source/formal_collection.py') not in item
                        for item in group):
        raise RuntimeError(f'Unexpected process in the old collection group {pgid}')
    # Published demonstrations have both an atomic archive and an atomic metadata marker.
    (run / 'status').write_text('REBALANCING\n')
    os.killpg(pgid, signal.SIGTERM)


def write_status(run, state):
    path = run / 'status'
    pending = path.with_suffix('.pending')
    pending.write_text(state + '\n')
    pending.replace(path)


def run(args, config, planned):
    run, raw, repo = args.collection, args.raw, args.repo
    if args.episodes:
        orchard_args = argparse.Namespace(
            run=run, destination=raw, orchard=repo / 'cache/memharvest_v33/simulation/mujoco_orchard',
            eg2=repo / 'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf', textures=run / 'maturity-preview',
        )
        collect(orchard_args, config, [planned[episode] for episode in args.episodes])
        return
    if not args.gpus:
        raise ValueError('No available worker devices')
    subprocess.run(['sha256sum', '--check', str(run / 'frozen-inputs.sha256')], check=True)
    completed = metadata_counts(raw, planned)
    if len(completed) == len(planned) or (run / 'status').read_text().strip() == 'COMPLETED':
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume_launcher:
        retire_launcher(args.resume_launcher, repo, run, raw)
    with (run / 'launcher.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        write_status(run, 'RUNNING')
        procs = []
        handles = []
        try:
            remaining = sorted(planned.keys() - metadata_counts(raw, planned))
            assignments = {gpu: remaining[i::len(args.gpus)] for i, gpu in enumerate(args.gpus)}
            (args.out / 'assignments.json').write_text(json.dumps(assignments, indent=2) + '\n')
            print('Resumed distribution', {gpu: len(ids) for gpu, ids in assignments.items()}, flush=True)
            for gpu, ids in assignments.items():
                if not ids:
                    continue
                log = (args.out / f'worker-gpu-{gpu}.log').open('a')
                handles.append(log)
                procs.append(subprocess.Popen(
                    [sys.executable, '-u', __file__, '--repo', str(repo), '--collection', str(run),
                     '--raw', str(raw), '--episodes', *ids],
                    env=os.environ | {'MUJOCO_EGL_DEVICE_ID': str(gpu)}, stdout=log, stderr=log,
                ))
            results = [proc.wait() for proc in procs]
            completed = metadata_counts(raw, planned)
            counts = Counter(planned[key]['kind'] for key in completed)
            print('Accepted', dict(counts), 'worker exit codes', results, flush=True)
            if any(results) or counts != {'S': 3000, 'R': 450} or any(raw.glob('*.failure')):
                raise RuntimeError('Resumed collection did not pass its acceptance criteria')
        except BaseException:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
            for proc in procs:
                proc.wait()
            write_status(run, 'INCOMPLETE')
            raise
        finally:
            for handle in handles:
                handle.close()
        write_status(run, 'COMPLETED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'collection', 'raw'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gpus', type=int, nargs='+')
    parser.add_argument('--resume-launcher', type=int)
    parser.add_argument('--episodes', nargs='+')
    args = parser.parse_args()
    config = json.loads((args.collection / 'scenes.json').read_text())
    run(args, config, {job['id']: job for job in plan_jobs(config)})


if __name__ == '__main__':
    main()

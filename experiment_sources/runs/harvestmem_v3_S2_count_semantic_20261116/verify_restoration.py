"""Check restored resources after the guarded experiment has finished."""
import datetime
import json
from pathlib import Path
import subprocess

R = Path(__file__).resolve().parent
state = json.loads((R / 'closed_loop_state.json').read_text())
assert state['validation_returncode'] == 0, state
assert (R / 'closed_loop_results.json').exists()
active, occupiers = [], []
worker_names = {'train_entry.py', 'serve_count.py', 'observe_configured.py',
                'closed_loop_validate.py', 'closed_loop_guard.py', 'offline_evaluate.py'}
for p in Path('/proc').iterdir():
    if not p.name.isdecimal():
        continue
    try:
        args = (p / 'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
    except (OSError, ProcessLookupError):
        continue
    if '/workspace/gpu_occupy.py' in args:
        occupiers.append({'container_pid': int(p.name), 'argv': args})
    if any(str(R / name) in args for name in worker_names):
        active.append({'container_pid': int(p.name), 'argv': args})
assert not active, active
assert len(occupiers) == 1, occupiers
def query(spec):
    return subprocess.check_output(['nvidia-smi', spec, '--format=csv,noheader,nounits'], text=True).strip()
gpus = query('--query-gpu=index,name,memory.used,utilization.gpu')
compute = query('--query-compute-apps=pid,process_name,used_memory,gpu_uuid')
assert len(gpus.splitlines()) == 4, gpus
assert len(compute.splitlines()) == 4, compute
assert len({x.split(',')[0].strip() for x in compute.splitlines()}) == 1, compute
result = {'verified_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'occupier_processes': occupiers, 'experiment_worker_processes': active,
          'gpu_csv_columns': 'index,name,memory.used MiB,utilization.gpu percent', 'gpu_snapshot': gpus,
          'compute_csv_columns': 'host_pid,process_name,used_memory MiB,gpu_uuid', 'compute_snapshot': compute,
          'four_gpu_occupancy_restored': True, 'all_experiment_workers_exited': True,
          'note': 'Container /proc and NVML host PID namespaces differ. L20 unchanged; HOMMI not restarted.'}
(R / 'resource_restoration.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False))

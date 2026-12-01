import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

repo, orchard, run, preview = sys.argv[1:]
trials = [{'grasp': n} for n in (-.004,-.002,-.001,.001,.002,.0035,.005,.0065,.008)]
trials += [{'grasp':.0035,'direction':[-.48,0,-1]}, {'grasp':.001,'tilt_by':.20}]
def attempt(index):
    dest = Path(preview) / 'initial-grasp-search' / f'trial-{index:02d}'
    dest.mkdir(parents=True, exist_ok=True)
    params = trials[index]
    proc = subprocess.run([sys.executable, str(Path(preview)/'validate_low.py'),repo, orchard, run, str(dest),
                           '--scene','L2-C','--target','Apple_010'], text=True, capture_output=True,
                          env={**os.environ,'MEMHARVEST_PLACE_TRIAL':json.dumps(params)})
    (dest/'run.log').write_text(proc.stdout + proc.stderr)
    output = dest/'low-placement-L2-C.json'
    record = json.loads(output.read_text())[0] if output.exists() else {'error':proc.stderr[-300:]}
    return index, params, record.get('success'), record.get('touchdown_speed_m_s'), record.get('contact_free_s'), record.get('error')
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
    for f in concurrent.futures.as_completed(executor.submit(attempt,i) for i in range(len(trials))):
        print(f.result(),flush=True)

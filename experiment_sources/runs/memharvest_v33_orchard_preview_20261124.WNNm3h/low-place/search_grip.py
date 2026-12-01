import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

repo, orchard, run, preview = sys.argv[1:]
trials = [
    {'direction': direction}
    for direction in [[-.48,0,-1],[-.62,0,-1],[-.78,-.16,-.62],[-.48,-.22,-1],[-.22,-.30,-1],
                      [-.25,.23,-1],[-.40,.33,-1],[-.13,.34,-1],[0.,-.32,-1],[0.,.22,-1]]
]
trials += [{'direction':[-.25,0,-1], 'twist': twist} for twist in (-.55,-.30,.30,.55)]
trials += [{'direction':[-.25,0,-1], 'tilt_by': v} for v in (.20,.25,.285)]
trials += [{'direction':[-.64,-.10,-.77], 'xy': [.035,.025], 'tilt_by': .22},
           {'direction':[-.70,-.20,-.72], 'xy': [.04,.035], 'tilt_by': .25}]
def attempt(index):
    dest = Path(preview) / 'placement-search' / f'trial-{index:02d}'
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

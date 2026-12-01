"""Fresh-process repeat with policy seeds declared before training finished."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from validate import RUN,lane

def main():
    first=json.loads((RUN/'after_summary.json').read_text())
    assert first['trials']==20 and first['successes']==20, 'Do not promote a failing checkpoint'
    for path,digest in json.loads((RUN/'source_hashes.json').read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    settings=json.loads((RUN/'holdout_predeclared.json').read_text())
    seeds=settings['policy_seeds']
    checkpoint=RUN/'ckpt/mme_vla_suite/k0_count_absolute/399'
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(lane,'holdout',checkpoint,seeds[g::4],g,settings['action_chunk']) for g in range(4)]
        rows=[r for f in futures for r in f.result()]
    result={'trials':len(rows),'successes':sum(r['outcome']=='success' for r in rows),
            'rows':rows,'predeclared':settings,'fresh_servers':True}
    (RUN/'holdout_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()

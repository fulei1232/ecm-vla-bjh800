"""Use the now-free fourth GPU while the other numerical comparisons finish."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from compare import RUN,lane

def main():
    rows=[json.loads(p.read_text()) for p in (RUN/'fixed_noise').glob('seed*/summary.json')]
    assert len(rows)==6 and all(r['outcome']=='success' for r in rows)
    owner=json.loads((RUN/'comparison_state.json').read_text())
    assert owner['validation_returncode'] is None, 'Comparison guard must still own the GPU reservation'
    memory=subprocess.check_output(['nvidia-smi','--id=3','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    assert int(memory.strip())<1024,memory
    for path,digest in json.loads((RUN/'source_hashes.json').read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    seeds=[7,17,37,47,57,67,77,87,97,107,117,127,137,147,157,167,177,187,197,207]
    checkpoint=Path(json.loads((RUN/'predeclared.json').read_text())['checkpoint'])
    settings={'policy_seeds':seeds,'numerics':'fixed_noise','scene_seed':4100000,'action_chunk':8,
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'occupier_restoration_owner':'comparison guard; this validation does not change GPU occupancy processes'}
    (RUN/'verify_predeclared.json').write_text(json.dumps(settings,indent=2))
    result=lane('verify',checkpoint,seeds,3,8,numerics='fixed_noise')
    summary={'trials':len(result),'successes':sum(r['outcome']=='success' for r in result),'rows':result,'settings':settings}
    (RUN/'verify_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()

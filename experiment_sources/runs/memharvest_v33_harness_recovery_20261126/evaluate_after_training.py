"""Compare the deployed harness to the unchanged final-training baseline at 20k."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

BASE = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126')
TRAIN = BASE.parent/'memharvest_v33_dagger_ft20k_20261126'


def state(status, **extra):
    p=BASE/'after-training-pipeline.json'
    pending=p.with_suffix('.pending')
    pending.write_text(json.dumps(dict(status=status,time=datetime.now(timezone.utc).isoformat(),**extra),indent=2)+'\n')
    pending.replace(p)


def main():
    try:
        deadline=time.monotonic()+12*3600
        while True:
            training=json.loads((TRAIN/'training-state.json').read_text())
            baseline=json.loads((TRAIN/'evaluation/pipeline.json').read_text())
            assert training['status']!='TRAINING_FAILED', training
            assert baseline['status']!='FAILED', baseline
            if baseline['status']=='COMPLETED':
                assert training['status']=='TRAINING_COMPLETED'
                break
            assert time.monotonic()<deadline
            state('WAITING_FOR_TRAINING_AND_BASELINE',training_status=training['status'],baseline_status=baseline['status'])
            time.sleep(30)
        manifest=json.loads((BASE/'after-training-source-sha256.json').read_text())
        for name,sha in manifest.items():
            assert hashlib.sha256((BASE/'after-training-source'/name).read_bytes()).hexdigest()==sha,name
        state('EVALUATING',checkpoint=20000)
        with (BASE/'final-20000-launch.log').open('ab') as log:
            subprocess.run(['/usr/bin/python3',str(BASE/'after-training-source/run.py'),
                '--name','final-20000','--disable','adaptive_chunks'],stdout=log,stderr=log,check=True)
        state('COMPLETED',report=str(BASE/'final-20000/comparison.json'))
    except BaseException as error:
        state('FAILED',error=repr(error))
        raise


if __name__=='__main__':
    main()

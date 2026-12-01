"""Wait for the first ablation to finish, then verify the revised recovery contract."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

BASE = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126')


def status(name, **extra):
    p = BASE/'v2-pipeline.json'
    pending = p.with_suffix('.pending')
    pending.write_text(json.dumps(dict(status=name,time=datetime.now(timezone.utc).isoformat(),**extra),indent=2)+'\n')
    pending.replace(p)


def main():
    try:
        deadline = time.monotonic()+3600
        while True:
            previous=json.loads((BASE/'fixed-chunk-18-r2/pipeline.json').read_text())
            if previous['status']=='COMPLETED':
                break
            assert previous['status']!='FAILED', previous
            assert time.monotonic()<deadline
            status('WAITING_FOR_ABLATION')
            time.sleep(20)
        for name, cases in [('v2-pilot',['Apple_005-050mm','Apple_007-050mm','Apple_001-100mm']),
                            ('fixed-chunk-v2-18',[])]:
            status('EVALUATING', profile=name)
            args=['/usr/bin/python3',str(BASE/'source-v2/run.py'),'--name',name,'--disable','adaptive_chunks']
            if cases:
                args+=['--cases',*cases]
            with (BASE/(name+'-launch.log')).open('ab') as log:
                subprocess.run(args,stdout=log,stderr=log,check=True)
        status('COMPLETED', report=str(BASE/'fixed-chunk-v2-18/comparison.json'))
    except BaseException as error:
        status('FAILED', error=repr(error))
        raise


if __name__=='__main__':
    main()

"""Run both bounded recovery profiles serially without touching training or old evaluation."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

BASE = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126')


def state(status, **details):
    p = BASE/'batch.json'
    tmp = p.with_suffix('.pending')
    tmp.write_text(json.dumps(dict(status=status, time=datetime.now(timezone.utc).isoformat(), **details),indent=2)+'\n')
    tmp.replace(p)


def main():
    try:
        for name, disabled in [('all-18', []), ('fixed-chunk-18', ['adaptive_chunks'])]:
            state('RUNNING', profile=name)
            with (BASE/(name+'-launch.log')).open('ab') as log:
                subprocess.run(['/usr/bin/python3',str(BASE/'source/run.py'),'--name',name,'--disable',*disabled],
                               stdout=log,stderr=log,check=True)
        state('COMPLETED', reports=[str(BASE/n/'comparison.json') for n in ('all-18','fixed-chunk-18')])
    except BaseException as error:
        state('FAILED', error=repr(error))
        raise


if __name__ == '__main__':
    main()

"""Start the second checkpoint only after all eighteen 20k cases have finished."""
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from zoneinfo import ZoneInfo

root=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/harness-generalization-20261126')
plan=json.loads((root/'plan.json').read_text())
rows=[json.loads((root/'20000'/c['id']/'result.json').read_text()) for c in plan]
assert len(rows)==18 and all(r['policy']['checkpoint'].endswith('/checkpoints/20000') for r in rows)
extra=json.loads((root/'extra20k.json').read_text())
pid=extra['pid']
args20=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
assert b'23853' in args20 and b'--checkpoint' in args20
os.kill(pid,signal.SIGTERM)
for _ in range(100):
    if not Path(f'/proc/{pid}').exists():
        break
    time.sleep(.2)
else:
    raise RuntimeError('Temporary 20k server has not exited')
args=[x.decode() for x in Path('/proc/683427/cmdline').read_bytes().split(b'\0') if x]
args[args.index('--port')+1]='23855'
checkpoint=args.index('--checkpoint')+1
args[checkpoint]=str(Path(args[checkpoint]).parent/'10000')
env={k.decode():v.decode() for a in Path('/proc/683427/environ').read_bytes().split(b'\0') if b'=' in a for k,v in [a.split(b'=',1)]}
env['CUDA_VISIBLE_DEVICES']='6'
with (root/'extra10k.log').open('ab') as log:
    child=subprocess.Popen(args,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
meta={'pid':child.pid,'port':23855,'gpu':6,'started':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
      '20k_completed_cases':len(rows),'20k_success':sum(r['strict_success'] for r in rows)}
(root/'extra10k.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta))

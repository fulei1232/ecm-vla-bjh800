"""Clone the existing 20k service onto an idle GPU; preserve all existing servers."""
import json
import os
from pathlib import Path
import subprocess

root=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_r1_1000_20261126')
memory=subprocess.check_output(['nvidia-smi','--id=6','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
assert int(memory.strip())==0, memory
args=[a.decode() for a in Path('/proc/683427/cmdline').read_bytes().split(b'\0') if a]
assert args[args.index('--checkpoint')+1].endswith('/checkpoints/20000')
args[args.index('--port')+1]='23856'
env={k.decode():v.decode() for row in Path('/proc/683427/environ').read_bytes().split(b'\0') if b'=' in row for k,v in [row.split(b'=',1)]}
env['CUDA_VISIBLE_DEVICES']='6'
with (root/'extra20k.log').open('ab') as log:
    child=subprocess.Popen(args,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
meta=dict(pid=child.pid,gpu=6,port=23856,checkpoint=20000)
(root/'extra20k.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(meta))

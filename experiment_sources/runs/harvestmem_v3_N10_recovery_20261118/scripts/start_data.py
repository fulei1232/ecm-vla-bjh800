from common import *
import subprocess
SIM=ROOT.parent/'robomme_benchmark/.venv/bin/python'
workers=[]
for i in range(4):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='2')
    with (RUN/'logs'/f'collect_{i}.log').open('w') as f:
        workers.append(subprocess.Popen([str(SIM),'-u',str(RUN/'scripts/collect.py'),str(i)],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT))
codes=[p.wait() for p in workers];write_json(RUN/'data_status.json',dict(codes=codes))

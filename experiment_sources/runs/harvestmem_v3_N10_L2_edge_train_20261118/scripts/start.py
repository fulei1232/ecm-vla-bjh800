from common import *
import subprocess,concurrent.futures
spec=json.loads((RUN/'protocol.json').read_text())
sim=ROOT.parent/'robomme_benchmark/.venv/bin/python'
write_json(RUN/'status.json',dict(phase='collect'))
def job(i):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i%4),OMP_NUM_THREADS='2')
    with (RUN/'logs'/f'collect_{i}.log').open('w') as f:
        return subprocess.run([str(sim),'-u',str(RUN/'scripts/collect.py'),str(i)],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
with concurrent.futures.ThreadPoolExecutor(4) as pool:codes=list(pool.map(job,range(len(spec['cases']))))
write_json(RUN/'data_status.json',codes);assert codes==[0]*len(codes),codes
subprocess.run([sys.executable,'-u',str(RUN/'scripts/run.py')],check=True)

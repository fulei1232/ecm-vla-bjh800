import concurrent.futures,os,subprocess,json
from pathlib import Path
out=Path(__file__).resolve().parent;source=Path(json.loads((out/'protocol.json').read_text())['source'])
cases=['control_1239_37_0','control_1239_7_16','rebalanced_1239_7_16','rebalanced_1239_37_16']
def run(item):
    gpu,name=item
    env=dict(os.environ,PYTHONPATH=str(source/'scripts'),CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2')
    with (out/f'extra_{name}.log').open('w') as f:
        p=subprocess.run(['/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python','-u',str(out/'branch.py'),name,'extra'],env=env,stdout=f,stderr=subprocess.STDOUT)
    assert p.returncode==0,(name,p.returncode)
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(run,enumerate(cases)))
(out/'extras_complete.json').write_text(json.dumps(dict(cases=cases,complete=True)))

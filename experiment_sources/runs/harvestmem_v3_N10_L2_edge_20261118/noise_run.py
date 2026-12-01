from pathlib import Path
import json,os,subprocess,concurrent.futures
out=Path(__file__).resolve().parent;protocol=json.loads((out/'protocol.json').read_text())
jax='/media/fulei/fuleivla/adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
sim='/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python'
dest=out/'noise_917_37_64';dest.mkdir(exist_ok=True)
def run(args):
    exe,gpu,file,name,*opts=args
    env=dict(os.environ,PYTHONPATH=str(Path(protocol['l2'])/'scripts'),CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_MEM_FRACTION='.57',OMP_NUM_THREADS='2')
    with (dest/f'{name}.log').open('w') as f:
        return subprocess.run([exe,'-u',str(out/file),*opts],env=env,cwd='/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning',stdout=f,stderr=subprocess.STDOUT).returncode
case='l2_917_37_64'
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    capture=pool.submit(run,(sim,2,'noise_branch.py','capture',case))
    predict=pool.submit(run,(jax,1,'noise_predict.py','inference'))
    if capture.result():(dest/'capture_failed').touch();raise RuntimeError('capture')
    assert predict.result()==0
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    codes=list(pool.map(run,[(sim,i%4,'noise_branch.py',str(s),case,str(s)) for i,s in enumerate([37,7,101,202,303,404])]))
(dest/'status.json').write_text(json.dumps(codes));assert codes==[0]*6

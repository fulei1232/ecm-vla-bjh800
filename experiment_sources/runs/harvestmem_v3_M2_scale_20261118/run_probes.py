"""Collect the already registered training deviations while experts are generated."""
import sys,os,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts'))
from common import *
spec=json.loads((RUN/'protocol.json').read_text());dest=RUN/'evals/train_deviation_collection'
assert not dest.exists()
for sub in ('logs','cases','results'):(dest/sub).mkdir(parents=True,exist_ok=True)
pairs=[dict(pair_id=i,row={**p['row'],'branch_split':'train_collection'},noise_seed=p['noise_seed']) for i,p in enumerate(spec['probes'])]
write_json(dest/'protocol.json',dict(adapter=spec['initial_checkpoint'],adapter_sha256=spec['initial_sha256'],base_hash=spec['base_hash'],pairs=pairs,seeds=[7,37],rest=spec['rest'],decision_spec=spec['decision_spec'],receipt_steps=2,workers=4,collection_only=True,whole_episode=False))
jax=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',FULLSTOP_EVAL_DIR=str(dest),
    PYTHONPATH=':'.join(map(str,[RUN/'scripts',ROOT/'scripts',ROOT/'scripts/harvestmem_v3',ROOT/'src',ROOT])))
with (RUN/'logs/train_deviation_collection.log').open('w') as log:
    subprocess.run([str(jax),'-u',str(RUN/'scripts/eval_run.py')],cwd=VENDOR,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

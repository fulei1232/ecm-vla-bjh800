"""One registered coverage comparison; finite stages and no outcome-driven retries."""
import os,sys,json,time,subprocess,concurrent.futures
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'scripts'))
from common import *

spec=json.loads((RUN/'protocol.json').read_text())
JAX=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
SIM=ROOT.parent/'robomme_benchmark/.venv/bin/python'
history=[]

def status(phase,**extra):
    write_json(RUN/'pipeline_status.json',dict(phase=phase,time=time.time(),history=history,**extra))

def job(exe,script,name,args=(),gpu='0',evaldir=None,arm=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_MEM_FRACTION='.75',
        PYTHONPATH=':'.join(map(str,[RUN/'scripts',ROOT/'scripts',ROOT/'scripts/harvestmem_v3',ROOT/'src',ROOT])))
    env.pop('FULLSTOP_EVAL_DIR',None);env.pop('NATIVE_STOP_ARM',None)
    if evaldir:env['FULLSTOP_EVAL_DIR']=str(evaldir)
    if arm:env['NATIVE_STOP_ARM']=str(RUN/'arms'/arm)
    with (RUN/'logs'/f'{name}.log').open('a') as log:
        p=subprocess.Popen([str(exe),'-u',str(script),*map(str,args)],cwd=VENDOR,env=env,stdout=log,stderr=subprocess.STDOUT)
        write_json(RUN/'logs'/f'{name}_process.json',dict(pid=p.pid,start=time.time(),script=str(script)))
        result=p.wait()
    history.append(dict(name=name,exit=result));assert result==0,(name,result)

def evaluation(name,checkpoint,pairs,whole=False,collection=False):
    dest=RUN/'evals'/name
    if (dest/'summary.json').exists():return
    assert not dest.exists(),f'partial evaluation requires explicit infrastructure recovery: {dest}'
    for sub in ('logs','cases','results'):(dest/sub).mkdir(parents=True,exist_ok=True)
    pairs=[dict(pair_id=i,**p) for i,p in enumerate(pairs)]
    write_json(dest/'protocol.json',dict(adapter=str(checkpoint),adapter_sha256=sha(checkpoint),base_hash=spec['base_hash'],pairs=pairs,seeds=sorted({p['noise_seed'] for p in pairs}),
        rest=spec['rest'],decision_spec=spec['decision_spec'],receipt_steps=2,workers=4,whole_episode=whole,memory_calibration=str(RUN/'memory/calibration.json')))
    status(name)
    script='collection_run.py' if collection else 'full_eval_run.py' if whole else 'eval_run.py'
    job(JAX,RUN/'scripts'/script,name,evaldir=dest)

try:
    initial=Path(spec['initial_checkpoint'])
    assert sha(initial)==spec['initial_sha256']
    write_json(RUN/'script_manifest.json',[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'scripts').glob('*.py'))])
    evaluation('collection',initial,spec['collection'],whole=True,collection=True)
    if not (RUN/'teacher_summary.json').exists():
        status('native_recovery_teachers')
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda i:job(SIM,RUN/'scripts/recover_native.py',f'recover_{i}',args=['--worker',i],gpu=i),range(4)))
        teachers=[json.loads(p.read_text()) for p in (RUN/'teachers').glob('case_*.json')]
        assert teachers and any(r['native_finish'] for r in teachers)
        write_json(RUN/'teacher_summary.json',dict(total=len(teachers),native40=sum(r['native_finish'] for r in teachers),
            usable_Ns=sorted({r['row']['N'] for r in teachers if r['native_finish']}),layouts=len({r['row']['layout_sha256'] for r in teachers}),
            invalid=[dict(pair=r['pair_id'],t=r['start_t'],N=r['row']['N']) for r in teachers if not r['native_finish']]))
    if not (RUN/'arms/coverage/samples/audit.json').exists():
        status('preparing_causal_native_samples');job(JAX,RUN/'scripts/prepare_native.py','prepare_native')
    for arm in ('control','coverage'):
        if not (RUN/'arms'/arm/'results/scale_2000_training.json').exists():
            status(f'training_{arm}_2000');job(JAX,RUN/'scripts/train.py',f'train_{arm}',gpu='0,1,2,3',arm=arm)
    control=json.loads((RUN/'arms/control/results/scale_2000_training.json').read_text())
    covered=json.loads((RUN/'arms/coverage/results/scale_2000_training.json').read_text())
    assert control['initial_sha256']==covered['initial_sha256']==spec['initial_sha256']
    assert control['updates']==covered['updates']==2000
    for i,r in enumerate(control['records']):
        if r['label']=='continue':assert control['exposures'][i]==covered['exposures'][i]
    old=Path(spec['old_run'])
    fresh_rows=[r for r in json.loads((old/'fresh/rows.json').read_text())['rows'] if r['k']==r['N']-1]
    paired=[dict(row={**r,'branch_split':'old_regression'},noise_seed=seed) for seed in (7,37) for r in spec['regression']]
    paired.extend(dict(row={**r,'branch_split':'prior_fresh_regression'},noise_seed=7) for r in fresh_rows)
    full=[dict(row=r,noise_seed=seed,count_source=source) for source in ('oracle','memory') for seed in (7,37) for r in spec['fresh']]
    for arm in ('control','coverage'):
        checkpoint=RUN/'arms'/arm/'checkpoints/scale_2000.npz'
        evaluation(f'{arm}_paired',checkpoint,paired)
        evaluation(f'{arm}_full',checkpoint,full,whole=True)
    assert sha(initial)==spec['initial_sha256']
    status('reporting');job(SIM,RUN/'report.py','report')
    status('complete',no_outcome_driven_updates=True,initial_unchanged=True,updates_per_arm=2000)
except BaseException as exc:
    status('failed',error=repr(exc));raise

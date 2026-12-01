import subprocess,time
from common import *
spec=json.loads((RUN/'protocol.json').read_text())
JAX=ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python'
assert sha(spec['initial_checkpoint'])==spec['initial_sha256']
write_json(RUN/'script_manifest.json',[dict(path=str(p),sha256=sha(p)) for p in sorted((RUN/'scripts').glob('*.py'))])
child=None;history=[]
def job(script,args,name,gpu,evaldir=None):
    global child
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',XLA_PYTHON_CLIENT_MEM_FRACTION='.75')
    if evaldir:env['FULLSTOP_EVAL_DIR']=str(evaldir)
    with (RUN/'logs'/f'{name}.log').open('w') as f:
        child=subprocess.Popen([str(JAX),'-u',str(RUN/'scripts'/script),*map(str,args)],cwd=VENDOR,env=env,stdout=f,stderr=subprocess.STDOUT)
        write_json(RUN/'status.json',dict(phase=name,pid=child.pid,time=time.time()))
        result=child.wait();history.append(dict(name=name,exit=result));assert result==0,(name,result)
def evaluate(arm,total,split,expanded=False):
    name=f'{arm}_{total}_{split}'+('_expanded' if expanded else '_gate');dest=RUN/'evals'/name;assert not dest.exists()
    if split=='holdout':assert arm in json.loads((RUN/'train_pass.json').read_text())['qualified']
    for sub in ['logs','cases','results']:(dest/sub).mkdir(parents=True,exist_ok=True)
    rows=[{**r,'branch_split':split} for r in spec[split] if not expanded or r['k']==9]
    seeds=spec['expanded_seeds'][2:] if expanded else spec['seeds']
    pairs=[dict(pair_id=i,row=r,noise_seed=s) for i,(s,r) in enumerate((s,r) for s in seeds for r in rows)]
    checkpoint=RUN/'checkpoints'/f'{arm}_{total}.npz'
    write_json(dest/'protocol.json',dict(adapter=str(checkpoint),adapter_sha256=sha(checkpoint),base_hash=spec['base_hash'],pairs=pairs,seeds=seeds,
        arm=arm,rest=spec['rest'],decision_spec=spec['decision_spec'],receipt_steps=2,workers=4,train_gate_pass_before_holdout=split!='holdout' or arm in json.loads((RUN/'train_pass.json').read_text())['qualified']))
    job('eval_run.py',[],name,'0',dest)
    return json.loads((dest/'summary.json').read_text())
try:
    assert json.loads((RUN/'data_status.json').read_text())==[0]*len(spec['cases'])
    if not (RUN/'samples/audit.json').exists():job('prepare.py',[],'prepare','0')
    total=400
    for arm in spec['arms']:
        name=f'{arm}_{total}'
        if not (RUN/'results'/f'{name}_training.json').exists():
            job('train.py',['--arm',arm,'--total',total],f'train_{name}','0,1,2,3')
    audits=[json.loads((RUN/'results'/f'{arm}_400_training.json').read_text()) for arm in spec['arms']]
    for key in ('updates','samples_sha256','initial_sha256','base_before','base_after','k0_hash'):
        assert audits[0][key]==audits[1][key],key
    for audit in audits:
        assert sum(audit['exposures'])==6400
        assert sum(n for n,r in zip(audit['exposures'],audit['records']) if r['k']==9)==3200
        assert all(sum(n for n,r in zip(audit['exposures'],audit['records']) if r['event']==e and r['k']==k)==400 for e in [r['id'] for r in spec['train']] for k in (9,10))
    for e in (907,917,918):
        for kind in ('hold','gentle'):
            assert sum(n for n,r in zip(audits[1]['exposures'],audits[1]['records']) if r['event']==e and r.get('source')=='edge_'+kind)==100
    import pickle
    import numpy as np
    bank=pickle.loads((RUN/'samples/bank.pkl').read_bytes())
    orders=[]
    for arm in spec['arms']:
        rows=[]
        for i in range(400):
            stop=[]
            for ids in bank['full']:
                event=bank['records'][ids[0]]['event'];candidates=bank['recovery'][event]
                if not candidates:index=ids[i%len(ids)]
                elif i%2==0:index=ids[(i//2)%len(ids)]
                elif arm=='control':index=candidates[(i//2)%len(candidates)]
                else:
                    kind='hold' if (i//2)%2==0 else 'gentle'
                    new_ids=bank['edge'][event][kind];index=new_ids[(i//4)%len(new_ids)]
                stop.append(index)
            rows.append(bank['continues']+stop)
        orders.append(rows)
    assert orders[0][0]==orders[1][0]
    for order,audit in zip(orders,audits):
        assert hashlib.sha256(np.asarray(order,dtype='<i4').tobytes()).hexdigest()==audit['order_sha256']
    first=[bank['samples'][i] for i in orders[0][0]]
    h=hashlib.sha256()
    for sample in first:
        for key,val in sorted(sample.items()):
            h.update(key.encode());h.update(np.asarray(val).tobytes())
    write_json(RUN/'batch_audit.json',dict(first_indices=orders[0][0],first_values_sha256=h.hexdigest(),
        identical_input_batches=True,shared_noise_seed=42,shared_first_fold_in=0,initial_sha256=spec['initial_sha256'],
        first_losses=[a['log'][0]['loss'] for a in audits],order_hashes_verified=True))

    qualified=[]
    for arm in spec['arms']:
        previous=RUN/'evals'/f'{arm}_400_train_gate'/'summary.json'
        result=json.loads(previous.read_text()) if previous.exists() else evaluate(arm,total,'train')
        if result['passed']:qualified.append(arm)
    write_json(RUN/'train_pass.json',dict(qualified=qualified,time=time.time()))
    for arm in qualified:evaluate(arm,total,'holdout')
    assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'script_manifest.json').read_text()))
    write_json(RUN/'status.json',dict(phase='complete',qualified=qualified,history=history))
except BaseException as e:
    write_json(RUN/'status.json',dict(phase='failed',error=repr(e),history=history,time=time.time()));raise
finally:
    if child and child.poll() is None:child.terminate()

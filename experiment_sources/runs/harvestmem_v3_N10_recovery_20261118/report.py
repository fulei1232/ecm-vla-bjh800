from common import *
from statistics import mean
import numpy as np
def read(path):
    return json.loads(path.read_text())
spec=read(RUN/'protocol.json');status=read(RUN/'status.json')
assert status['phase']=='complete'
assert sha(spec['initial_checkpoint'])==spec['initial_sha256']
manifest=read(RUN/'script_manifest.json')+read(RUN/'protected.json')
assert all(sha(entry['path'])==entry['sha256'] for entry in manifest)
bank=read(RUN/'samples/audit.json')
assert sha(RUN/'samples/bank.pkl')==bank['sha256']
labels=sorted((RUN/'teachers').glob('*.json'))
assert len(labels)==12
prior_dir=LAST/'evals/full_coverage_1600_train_gate'
for label in labels:
    m=read(label)
    assert sha(label.with_suffix('.npz'))==m['file_sha'] and m['native_hold']==40
    assert sha(prior_dir/'cases'/f"pair_{m['pair']:03d}_k10"/'steps.jsonl')==m['source_sha']
target={(c['event'],c['seed']) for c in spec['cases']}
def table(directory):
    run=read(directory/'summary.json');cases=[]
    for pair in run['pairs']:
        a,b=pair['k9'],pair['k10']
        assert pair['exact_anchor'] and not a['error'] and not b['error']
        steps=(directory/'cases'/f"pair_{pair['pair_id']:03d}_k10"/'steps.jsonl')
        with steps.open() as f:
            for _ in range(16):frame=json.loads(next(f))
        rest=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933]);err=np.asarray(frame['q'][:7])-rest
        cases.append(dict(event=b['event_id'],seed=b['noise_seed'],physical=b['physical_k'],first_stop=b['first_signal'],first_continue=a['first_signal'],
                          strict=pair['strict_success'],stop=b['strict_success'],native_stop=b['behavior_success'],continuation=a['strict_success'],max_hold=b['max_finish_streak'],first16_error=err.tolist(),end=b['end']))
    k9=[c for c in cases if c['physical']==9]
    return dict(per_seed=run['per_seed'],n=len(cases),first=sum(c['first_stop']=='stop' and c['first_continue']=='continue' for c in cases),
                strict_stop=sum(c['stop'] for c in cases),strict=sum(c['strict'] for c in cases),physical_n=len(k9),
                next_pick=sum(c['continuation'] for c in k9),physical_pair=sum(c['strict'] for c in k9),cases=cases)
rows={};hold={};fits={};hashes={};updates={}
for arm in spec['arms']:
    name=arm+'_400';tr=read(RUN/'results'/f'{name}_training.json')
    assert tr['base_before']==tr['base_after'] and tr['base_before']['sha256']==spec['base_hash'] and tr['gate_off_exact'] and tr['initial_sha256']==spec['initial_sha256']
    assert tr['updates']==400 and sum(tr['exposures'])==6400 and tr['samples_sha256']==bank['sha256']
    with np.load(spec['initial_checkpoint']) as x,np.load(RUN/'checkpoints'/f'{name}_start.npz') as y: assert set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x.files)
    hashes[arm]=sha(RUN/'checkpoints'/f'{name}.npz');assert hashes[arm]==tr['checkpoint_sha256']
    directory=RUN/'evals'/f'{name}_train_gate';integ=read(directory/'server_integrity.json');assert integ['adapter_memory_unchanged'] and integ['adapter_sha256']==hashes[arm]
    rows[arm]=table(directory)
    passed=all(s['strict_pairs']==8 for s in rows[arm]['per_seed']);assert passed==(arm in status['qualified'])
    held=RUN/'evals'/f'{name}_holdout_gate';assert held.exists()==passed
    if passed:hold[arm]=table(held)
    fit=read(RUN/'results'/f'{name}_teacher_fit.json')['rows']
    fits[arm]={k:mean(r['mean_joint_error'] for r in group) for k,group in [('initial_target',[r for r in fit if r['k']==10 and r['offset']==0 and r['event'] in {907,917,918}]),('deviations',[r for r in fit if r.get('source')=='actual_deviation'])]}
    updates[arm]=dict(initial_target=sum(v for v,r in zip(tr['exposures'],tr['records']) if r['k']==10 and r['offset']==0 and r['event'] in {907,917,918}),correction=sum(v for v,r in zip(tr['exposures'],tr['records']) if r.get('source')=='actual_deviation'))
assert updates['initial']['initial_target']>updates['control']['initial_target'] and updates['recovery']['correction']==600
result=dict(protocol_sha256=sha(RUN/'protocol.json'),initial_sha256=spec['initial_sha256'],checkpoint_hashes=hashes,previous=table(prior_dir),train=rows,holdout=hold,fit= fits,exposures=updates,corrections=[read(p) for p in labels],qualified=status['qualified'])
write_json(RUN/'outcome.json',result)
print(json.dumps({k:[v['strict'],v['next_pick'],v['physical_pair']] for k,v in rows.items()}))

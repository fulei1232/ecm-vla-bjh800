"""Fixed-checkpoint holdout predictions and preregistered k/N interventions."""
import argparse
import copy
import json
import time
from common import *
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi.models import model as model_lib
from openpi.training.data_loader import transform_dataset
from openpi.shared import nnx_utils
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition

parser=argparse.ArgumentParser()
parser.add_argument('--arm',choices=['baseline','mixed_N','single_N10'],required=True)
args=parser.parse_args()
spec=json.loads((RUN/'protocol.json').read_text())
if args.arm!='baseline':
    assert json.loads((RUN/f'{args.arm}_training_complete.json').read_text())['optimizer_updates']==400
rows=[r for r in json.loads((RUN/'events.json').read_text()) if r['split']=='holdout' and (args.arm!='single_N10' or r['N']==10)]
cfg,dc,ds,output=data_contract()
requests=[]
lookup={}

def add(row,k,n,kind,active=True):
    key=(row['id'],k,n,active)
    if key in lookup:
        requests[lookup[key]]['kinds'].append(kind)
        return
    req={**row,'request_id':len(requests),'input_k':k,'prompt_N':n,'active':active,'kinds':[kind]}
    lookup[key]=len(requests)
    requests.append(req)

for row in rows:
    add(row,row['k'],row['N'],'natural')
    if args.arm=='baseline': continue
    add(row,row['k'],row['N'],'gate_off',False)
    if row['id'] in spec['offline']['intervention_event_ids']:
        n=row['N']
        for k,kind in [(n-1,'boundary_continue'),(n,'boundary_stop'),(n-2,'same_continue_low'),(n-1,'same_continue_high')]:
            add(row,k,n,kind)
        if n<10:
            add(row,n,n,'same_stop_low')
            add(row,n+1,n,'same_stop_high')
        if args.arm=='mixed_N':
            add(row,2,2,'prompt_stop')
            add(row,2,3,'prompt_continue')

rawcache={}
class Queries:
    def __len__(self): return len(requests)
    def __getitem__(self,i):
        req=requests[i]
        if req['id'] not in rawcache:
            raw=ds[req['sample_index']]
            assert int(raw['epis_idx'])==req['episode'] and int(raw['step_idx'])==req['t']
            rawcache[req['id']]=raw
        raw=rawcache[req['id']]
        original=f"exactly {req['N']} fruits"
        assert raw['prompt'].count(original)==1
        prompt=raw['prompt'].replace(original,f"exactly {req['prompt_N']} fruits")
        return {**raw,'prompt':prompt,'count_k':np.int32(req['input_k']),'decision_active':np.bool_(req['active'])}

tx=transform_dataset(Queries(),dc)
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16))
model.eval()
before=base_hash(model)
install_count_condition(model,seed=spec['seed'])
base_sample=nnx_utils.module_jit(model.sample_actions)
if args.arm!='baseline': load_adapter(model,RUN/'checkpoints'/f'{args.arm}_step400.npz')
sample=nnx_utils.module_jit(model.sample_actions)
noise=jnp.repeat(jax.random.normal(jax.random.key(7),(1,20,32)),8,axis=0)
predictions=[]
commands=[]
same_process_off_checks=0
start=time.monotonic()
for offset in range(0,len(requests),8):
    indices=list(range(offset,min(offset+8,len(requests))))
    padded=indices+[indices[-1]]*(8-len(indices))
    samples=[tx[i] for i in padded]
    batch=jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*samples)
    observation=HistAugObservation.from_dict(batch)
    predicted=np.asarray(sample(jax.random.key(7),observation,noise=noise))
    assert np.isfinite(predicted).all()
    off=[j for j,i in enumerate(indices) if not requests[i]['active']]
    if off:
        reference=np.asarray(base_sample(jax.random.key(7),observation,noise=noise))
        for j in off:
            assert np.array_equal(predicted[j],reference[j]),('same_process_gate_off',requests[indices[j]])
        same_process_off_checks+=len(off)
    for j,i in enumerate(indices):
        normalized=predicted[j]
        physical=output({'state':np.asarray(observation.state[j]).copy(),'actions':normalized.copy()})['actions']
        assert physical.shape==(20,8) and np.isfinite(physical).all()
        predictions.append(normalized)
        commands.append(physical)
    if offset%64==0: print('PREDICT',args.arm,offset,len(requests),time.monotonic()-start,flush=True)

predictions=np.stack(predictions)
commands=np.stack(commands)
checks={}
if args.arm!='baseline':
    base_meta=json.loads((RUN/'baseline_predictions.json').read_text())['requests']
    base=np.load(RUN/'baseline_predictions.npz')
    base_by_id={r['id']:r['request_id'] for r in base_meta}
    cross_process_max=0.
    for req in requests:
        if 'gate_off' in req['kinds']:
            idx=req['request_id'];bid=base_by_id[req['id']]
            cross_process_max=max(cross_process_max,float(np.max(abs(commands[idx]-base['commands'][bid]))))
    assert same_process_off_checks==len(rows)
    checks['all_holdout_gate_off_exact']=True
    checks['gate_off_comparison_scope']='same process, same batch, same observation/noise, original zero branch versus trained branch'
    checks['separate_baseline_process_command_max_difference']=cross_process_max
    changes=[]
    for row in rows:
        if row['id'] not in spec['offline']['intervention_event_ids']:continue
        a=lookup[(row['id'],row['N']-1,row['N'],True)]
        b=lookup[(row['id'],row['N'],row['N'],True)]
        changes.append({'event_id':row['id'],'normalized_first4_max':float(np.max(abs(predictions[a,:4,:8]-predictions[b,:4,:8]))),
                        'command_first4_max':float(np.max(abs(commands[a,:4]-commands[b,:4])))})
    checks['boundary_command_differences']=changes
assert base_hash(model)==before
np.savez(RUN/f'{args.arm}_predictions.npz',normalized=predictions,commands=commands)
write_json(RUN/f'{args.arm}_predictions.json',dict(arm=args.arm,requests=requests,checks=checks,
    original_K0_unchanged=True,checkpoint_step=0 if args.arm=='baseline' else 400,
    policy_noise_seed=7,complete=True,wall_s=time.monotonic()-start,
    scope='predictions only; decisions require the matched-anchor execution results'))
print('PREDICTIONS_COMPLETE',args.arm,len(requests),flush=True)

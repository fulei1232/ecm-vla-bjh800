"""Offline count readout and paired causal action probes on existing held-out replays."""
import argparse,dataclasses,hashlib,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
from openpi.shared import nnx_utils,image_tools
from mme_vla_suite.training import config as configs
from mme_vla_suite.policies.policy_config import create_trained_policy
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.shared.data_utils import pool_tokens_to_size
from memory_management import action_representation
from count_extension import RUN,ROOT,CountConfig,CountDataset
REST=np.array([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
FROZEN=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'

def load_policy(checkpoint):
 checkpoint=Path(checkpoint);cfg=configs.get_config('mme_vla_suite')
 mi=json.loads((checkpoint.parent/'model_input_config.json').read_text())
 model=dataclasses.replace(cfg.model,**mi)
 aux=checkpoint.parent/'count_config.json'
 if aux.exists():model=CountConfig(**{f.name:getattr(model,f.name) for f in dataclasses.fields(model)},count_loss_weight=json.loads(aux.read_text())['count_loss_weight'])
 cfg=dataclasses.replace(cfg,model=model,data=action_representation.configure(cfg.data,'absolute_joint'))
 # Official loader deliberately retains native BF16 and default ten denoising steps.
 policy=create_trained_policy(cfg,checkpoint,seed=7)
 policy._model.eval()
 return policy,cfg

def feature_cache(policy):
 audit={}
 for ep in [214,221,232]:
  p=RUN/f'episodes/{ep}'
  if (p/'features.npy').exists():continue
  imgs=np.load(p/'raw.npz')['image'];out=[]
  for start in range(0,len(imgs),16):
   block=jnp.asarray(imgs[start:start+16].astype(np.float32)/255.*2.-1.)
   block=image_tools.resize_with_pad(block,224,224)[:,None]
   feature=pool_tokens_to_size(policy._vision_encode(block),16)
   out.append(np.asarray(feature,dtype=np.float32)[:,0])
  features=np.concatenate(out);assert features.shape==(len(imgs),16,2048) and np.isfinite(features).all()
  np.save(p/'features.npy',features);audit[ep]={'frames':len(imgs),'feature_shape':list(features.shape),'vision_source':str(FROZEN),'no_labels_used':True}
 # Check cached training features against the exact inference preprocessing used for held-out data.
 p=RUN/'episodes/0';imgs=np.load(p/'raw.npz')['image'][[30,164,297]]
 block=image_tools.resize_with_pad(jnp.asarray(imgs.astype(np.float32)/255.*2.-1.),224,224)[:,None]
 fresh=np.asarray(pool_tokens_to_size(policy._vision_encode(block),16),np.float32)[:,0]
 old=np.load(p/'features.npy',mmap_mode='r')[[30,164,297]]
 audit['training_cache_parity']={'mean_absolute_difference':float(abs(fresh-old).mean()),'max_absolute_difference':float(abs(fresh-old).max()),'relative_rms':float(np.sqrt(((fresh-old)**2).mean())/np.sqrt((old**2).mean()))}
 assert audit['training_cache_parity']['relative_rms']<.02,audit
 (RUN/'heldout_feature_audit.json').write_text(json.dumps(audit,indent=2))
 print('feature_cache_complete',audit,flush=True)

class Evaluator:
 def __init__(self,policy,cfg,checkpoint):
  self.policy=policy;self.checkpoint=Path(checkpoint);self.cache={};self.rows=[]
  setting=json.loads((self.checkpoint.parent/'memory_sampling.json').read_text())
  spec=json.loads((RUN/('count_aux.json' if setting['temporal_index']=='order' else 'control.json')).read_text())
  dc=cfg.data.create(cfg.assets_dirs,cfg.model)
  dc=dataclasses.replace(dc,norm_stats={'state':policy.state_norm_stats})
  # Prefer checkpoint normalization, already loaded into policy by the native loader.
  self.ds=CountDataset(spec['dataset'],dc,None,20)
  self.ds.norm=policy.state_norm_stats;self.ds.quantile=policy.use_quantiles
  self.has_count=hasattr(policy._model,'count_logits') and setting['temporal_index']=='order'
  self.count_fn=nnx_utils.module_jit(policy._model.count_logits) if self.has_count else None
 def episode(self,ep):
  if ep not in self.cache:
   p=RUN/f'episodes/{ep}';self.cache[ep]=(json.loads((p/'metadata.json').read_text()),dict(np.load(p/'raw.npz')),np.load(p/'states.npy'),json.loads((p/'gt.json').read_text()))
  return self.cache[ep]
 def observation(self,ep,t,history_t=None,variant=0,mode='full'):
  meta,raw,states,gt=self.episode(ep);h=t if history_t is None else history_t
  packed=self.ds.pack(ep,h,variant,current_t=t if history_t is not None else None)
  if history_t is not None:
   # Counterfactual holds the entire time-position/mask channel fixed at the current query.
   native=self.ds.pack(ep,t,0)
   for key in ['static_pos_emb','static_mask']:packed[key]=native[key]
  n=int(packed['static_mask'].sum())
  if mode=='clear':
   packed['static_image_emb'][:n-16]=0.;packed['static_state_emb'][:n-16]=0.;packed['static_mask'][:n-16]=False
  elif mode=='tile_current':
   for key in ['static_image_emb','static_state_emb']:
    packed[key][:n]=np.tile(packed[key][n-16:n],(n//16,1))
  assert set(packed)=={'static_image_emb','static_pos_emb','static_state_emb','static_mask'}
  obs={'observation/image':raw['image'][t],'observation/wrist_image':raw['wrist_image'][t],'observation/state':states[t],
       'prompt':meta['prompt'].lower(),**packed}
  inputs=self.policy._input_transform(obs)
  assert 'count_target' not in inputs and 'phase_target' not in inputs
  return HistAugObservation.from_dict(jax.tree.map(lambda x:jnp.asarray(x)[None,...],inputs))
 def count(self,ep,t,variant=0):
  if not self.has_count:return None
  obs=self.observation(ep,t,variant=variant)
  logits=np.asarray(self.count_fn(obs))[0]
  return {'prediction':int(logits.argmax()),'probabilities':np.asarray(jax.nn.softmax(jnp.asarray(logits))).tolist()}
 def action(self,ep,t,seed,history_t=None,variant=0,mode='full'):
  obs=self.observation(ep,t,history_t,variant,mode)
  _,rng=jax.random.split(jax.random.key(seed))
  pred=self.policy._sample_actions(rng,obs)
  out=self.policy._output_transform({'state':np.asarray(obs.state[0]),'actions':np.asarray(pred[0])})
  actions=np.asarray(out['actions']);meta,raw,state,gt=self.episode(ep);h=t if history_t is None else history_t
  expert=raw['actions'][np.minimum(np.arange(h,h+20),len(raw['actions'])-1)]
  maxrest=float(abs(actions[:16,:7]-REST).max());decision=2 if maxrest<=.05 else 1 if maxrest>=.10 else -1
  count_prediction=int(np.asarray(self.count_fn(obs))[0].argmax()) if self.has_count else None
  return {'episode':ep,'current_t':t,'history_t':h,'seed':seed,'variant':variant,'mode':mode,
    'history_count':int(np.load(RUN/f'episodes/{ep}/counts.npy')[h]),'count_prediction':count_prediction,'decision':decision,'first16_max_rest_error':maxrest,
    'first4_max_rest_error':float(abs(actions[:4,:7]-REST).max()),'first4_joint_mae':float(abs(actions[:4,:7]-expert[:4,:7]).mean()),
    'first20_joint_mae':float(abs(actions[:20,:7]-expert[:20,:7]).mean()),'gripper_first4_correct':bool(np.array_equal(actions[:4,7]>0,expert[:4,7]>0)),
    'first4_expert_motion':float(abs(expert[:4,:7]-state[t,:7]).max()),'first4_predicted_motion':float(abs(actions[:4,:7]-state[t,:7]).max()),
    'actions':actions.tolist(),
    'current_input_sha256':hashlib.sha256(raw['image'][t].tobytes()+raw['wrist_image'][t].tobytes()+state[t].tobytes()).hexdigest(),
    'position_sha256':hashlib.sha256(np.asarray(obs.static_pos_emb).tobytes()).hexdigest()}
 def auxiliary_gradient_audit(self,ep):
  meta,*_=self.episode(ep);t=meta['boundary_steps'][0];obs=self.observation(ep,t)
  filt=nnx.All(nnx.Param,lambda path,value:bool(path) and (path[0]=='mem_encoder' or str(path[0]).startswith('count_')))
  def digest():
   state=nnx.state(self.policy._model,filt)
   return hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in jax.tree.leaves(state))).hexdigest()
  before=digest()
  def loss(model):return -jax.nn.log_softmax(model.count_logits(obs))[0,1]
  grads=nnx.grad(loss,argnums=nnx.DiffState(0,filt))(self.policy._model)
  norms={str(k):float(np.sqrt(sum(np.square(np.asarray(x,dtype=np.float32)).sum() for x in jax.tree.leaves(v)))) for k,v in grads.items()}
  assert before==digest() and all(np.isfinite(x) for x in norms.values()),norms
  return {'auxiliary_ce_only_gradient_norms':norms,'parameters_unchanged':True,'episode':ep,'t':t,'gt_count':1,'no_optimizer_update':True}
 def evaluate(self,episodes):
  count_rows=[];action_rows=[];pair_rows=[];negative_rows=[]
  for ep in episodes:
   meta,raw,states,gt=self.episode(ep);t1,t2=meta['boundary_steps']
   for label,anchor in [(0,30),(1,t1),(2,t2)]:
    for t in range(anchor,anchor+6):
     for variant in [0,11,23]:
      c=self.count(ep,t,variant)
      if c is not None:count_rows.append({'episode':ep,'t':t,'true_count':label,'variant':variant,**c})
   # Native execution quality at start, approach, continue, return, and hold.
   approaches=[i for i,g in enumerate(gt) if g['phase']=='approach']
   phase_points=[('start',30),('continue',t1),('stop',t2),('hold',min(t2+24,len(gt)-1))]
   if approaches:phase_points += [('approach_first',approaches[0]),('approach_second',approaches[-1])]
   for phase,t in phase_points:
    for seed in [7,37,87]:action_rows.append({'phase':phase,**self.action(ep,t,seed)})
   if meta['pair_valid']:
    for current in [t1,t2]:
     for seed in [7,37,87]:
      for donor in [t1,t2]:
       for variant in [0,11,23]:
        row=self.action(ep,current,seed,history_t=donor,variant=variant)
        row['correct']=row['decision']==row['history_count'];pair_rows.append(row)
      for mode in ['clear','tile_current']:negative_rows.append(self.action(ep,current,seed,mode=mode))
   # Wind disturbances must not increment the learned count; these examples are not used in training.
   result=json.loads((Path(meta['source'])/'result.json').read_text())
   for event in result['wind_events']:
    for t in [event['step']-2,event['step']+2]:
     c=self.count(ep,t)
     if c is not None:count_rows.append({'episode':ep,'t':t,'true_count':int(np.load(RUN/f'episodes/{ep}/counts.npy')[t]),'variant':0,'wind_negative':True,**c})
   print('evaluated_episode',ep,'counts',len(count_rows),'actions',len(action_rows),'pairs',len(pair_rows),flush=True)
  for row in pair_rows:
   matches=[x for x in pair_rows if x['episode']==row['episode'] and x['current_t']==row['current_t'] and x['seed']==row['seed']]
   assert all(x['current_input_sha256']==row['current_input_sha256'] and x['position_sha256']==row['position_sha256'] for x in matches)
  clean=[r for r in count_rows if not r.get('wind_negative')];native=[r for r in clean if r['variant']==0];aug=[r for r in clean if r['variant']!=0]
  mean=lambda xs:float(np.mean(xs)) if len(xs) else None
  accuracy=lambda xs:mean([r['prediction']==r['true_count'] for r in xs])
  p0=[r for r in pair_rows if r['variant']==0];pv=[r for r in pair_rows if r['variant']!=0]
  def both_branches_accuracy(rows):
   groups={}
   for row in rows:groups.setdefault(tuple(row[k] for k in ['episode','current_t','seed','variant']),[]).append(row)
   assert all(len(v)==2 and {r['history_count'] for r in v}=={1,2} for v in groups.values())
   return mean([all(r['correct'] for r in v) for v in groups.values()])
  agreement=[]
  for row in pv:
   base=next(r for r in p0 if all(r[k]==row[k] for k in ['episode','current_t','history_t','seed']))
   agreement.append(row['decision']==base['decision'])
  summary={'native_count_accuracy':accuracy(native),'time_variant_count_accuracy':accuracy(aug),
    'native_pair_count_accuracy':mean([r['count_prediction']==r['history_count'] for r in p0]) if self.has_count else None,
    'time_variant_pair_count_accuracy':mean([r['count_prediction']==r['history_count'] for r in pv]) if self.has_count else None,
    'native_pair_action_accuracy':both_branches_accuracy(p0),'time_variant_pair_action_accuracy':both_branches_accuracy(pv),
    'native_branch_action_accuracy':mean([r['correct'] for r in p0]),'time_variant_branch_action_accuracy':mean([r['correct'] for r in pv]),
    'time_variant_decision_agreement':mean(agreement),'native_action_mae':mean([r['first20_joint_mae'] for r in action_rows]),
    'native_first4_action_mae':mean([r['first4_joint_mae'] for r in action_rows]),
    'wind_negative_accuracy':accuracy([r for r in count_rows if r.get('wind_negative')]),
    'count_confusion':[[sum(r['true_count']==i and r['prediction']==j for r in clean) for j in range(3)] for i in range(3)],
    'paired_episodes':sorted({r['episode'] for r in pair_rows}),'count_queries':len(count_rows),'native_action_queries':len(action_rows),'paired_action_queries':len(pair_rows)}
  return {'auxiliary_gradient_audit':self.auxiliary_gradient_audit(episodes[0]) if self.has_count else None,'checkpoint':str(self.checkpoint),'episodes':episodes,'summary':summary,'counts':count_rows,'native_actions':action_rows,'paired_actions':pair_rows,'negative_history_controls':negative_rows}

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',default=str(FROZEN));p.add_argument('--features',action='store_true');p.add_argument('--split',choices=['validation','test','training']);p.add_argument('--out',type=Path);a=p.parse_args()
 policy,cfg=load_policy(a.checkpoint)
 if a.features:feature_cache(policy);return
 episodes={'validation':[214],'test':[221,232],'training':[0,11,20]}[a.split]
 result=Evaluator(policy,cfg,a.checkpoint).evaluate(episodes)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result['summary']),flush=True)
if __name__=='__main__':main()

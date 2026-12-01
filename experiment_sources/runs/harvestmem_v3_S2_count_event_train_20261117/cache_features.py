"""Frozen actor vision features only; its weights and action inputs are untouched."""
import argparse,hashlib,json
import numpy as np
from settings import *
from eval_checkpoint import load_policy
from probe_factors import digest_model

def main():
 p=argparse.ArgumentParser();p.add_argument('lane',type=int);a=p.parse_args()
 policy,_=load_policy(FROZEN);before=digest_model(policy._model)
 norm={'q01':np.asarray(policy.state_norm_stats.q01).tolist(),'q99':np.asarray(policy.state_norm_stats.q99).tolist(),'use_quantiles':policy.use_quantiles}
 assert norm['use_quantiles']
 (R/f'normalization_lane{a.lane}.json').write_text(json.dumps(norm))
 for i,name in enumerate(EPISODES):
  if i%4!=a.lane:continue
  dest=R/'data'/name;dest.mkdir(parents=True,exist_ok=True)
  if name.startswith('expert_'):
   ep=int(name.split('_')[1]);old=OLD/f'episodes/{ep}';meta=json.loads((old/'metadata.json').read_text())
   raw=dict(np.load(old/'raw.npz'));state=np.load(old/'states.npy');counts=np.load(old/'counts.npy');gt=json.loads((old/'gt.json').read_text())
   for t,row in enumerate(gt):assert int(counts[t])==sum(f['in_basket'] and f['present'] and not f['wind_detached'] for f in row['fruits'])
   # This is evaluation-only masking, never a count-model input.
   ready=np.zeros(len(state),bool)
   for anchor in [30,*meta['boundary_steps']]:ready[anchor:min(anchor+6,len(ready))]=True
   for key,v in [('states',state),('counts',counts),('ready',ready)]:np.save(dest/f'{key}.npy',v)
   metadata={'name':name,'split':EXPERTS[ep],'frames':len(state),'source_kind':'existing_demonstration','source':str(old),'raw_source':str(old/'raw.npz'),
             'count_label_mismatches':0,'count_histogram':np.bincount(counts,minlength=3).tolist(),'pair_valid':meta['pair_valid'],'boundary_steps':meta['boundary_steps']}
  else:
   metadata=json.loads((dest/'metadata.json').read_text());raw=dict(np.load(dest/'raw.npz'));state=np.load(dest/'states.npy')
  policy.reset();features=[];n=len(state)
  ends=list(range(30,n,4))
  if not ends or ends[-1]!=n-1:ends.append(n-1)
  start=0
  for end in ends:
   policy.add_buffer({'images':raw['image'][start:end+1,None],'state':state[start:end+1],'exec_start_idx':30})
   for t in range(start,end+1):features.append(np.asarray(policy.mem_buffer._history_feats[t]['image_emb_4x4'],np.float32)[0])
   start=end+1
  features=np.asarray(features);assert features.shape==(n,16,2048) and np.isfinite(features).all()
  static=np.zeros(n,bool)
  for t in range(1,n):static[t]=np.max(abs(state[t]-state[t-1]))<.002 and np.mean(abs(raw['image'][t].astype(np.float32)-raw['image'][t-1]))<.5
  np.save(dest/'features.npy',features);np.save(dest/'static.npy',static)
  metadata.update(feature_shape=list(features.shape),feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),frozen_vision_parameter_hash=before)
  (dest/'metadata.json').write_text(json.dumps(metadata,indent=2));print('features',name,n,flush=True)
 assert before==digest_model(policy._model)
 (R/f'feature_lane{a.lane}_audit.json').write_text(json.dumps({'actor_parameters_unchanged':True,'actor_parameter_hash':before,'lane':a.lane},indent=2))
if __name__=='__main__':main()

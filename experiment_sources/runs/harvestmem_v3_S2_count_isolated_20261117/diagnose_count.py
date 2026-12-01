"""Frozen head diagnostics after the failed gate. No checkpoint reselection or optimization."""
import json
import numpy as np
import torch
from settings import *
from side_count import *

def main():
 torch.set_num_threads(4);device='cpu';selected=json.loads((R/'selected_count.json').read_text());model=SideCount().eval()
 model.load_state_dict(torch.load(selected['checkpoint'],map_location='cpu',weights_only=True)['model'])
 rows=[]
 for name in ['expert_0','expert_11','expert_20','expert_100','expert_111','expert_120','train_failed87','train_early37','train_policy7']:
  rows.append(evaluate_episode(model,load_episode(name),0,device))
 probes=[]
 for name in ['expert_214','expert_221','expert_232']:
  ep=load_episode(name);ts=ep['metadata']['boundary_steps'];target_length=max(ts)+1
  for current in ts:
   for donor in ts:
    f=np.array(ep['features'][:donor+1]);s=ep['states'][:donor+1].copy();f[-1]=ep['features'][current];s[-1]=ep['states'][current]
    for mode in ['full','same_length_initial_padding','clear','tile_current']:
     if mode=='full':ff,ss=f,s
     elif mode=='same_length_initial_padding':
      padding=target_length-len(s);ff=np.concatenate([np.repeat(f[:1],padding,axis=0),f]);ss=np.concatenate([np.repeat(s[:1],padding,axis=0),s])
     elif mode=='clear':ff,ss=f[-1:],s[-1:]
     else:ff,ss=np.repeat(f[-1:],target_length,axis=0),np.repeat(s[-1:],target_length,axis=0)
     p=predict_sequence(model,ff,ss,device)[-1]
     probes.append({'name':name,'current':current,'donor':donor,'mode':mode,'frames':len(ss),'count':int(ep['counts'][donor]),'prediction':int(p.argmax()),'probabilities':p.tolist()})
 a,b=load_episode('expert_232'),load_episode('expert_221');assert len(a['states'])==len(b['states']);factor=[]
 for vision in [a,b]:
  for state in [a,b]:
   p=predict_sequence(model,vision['features'],state['states'],device);pred=p.argmax(-1)
   factor.append({'visual_source':vision['name'],'state_source':state['name'],'prediction_histogram':np.bincount(pred,minlength=3).tolist(),'readouts_at_232_boundaries':[{'t':t,'prediction':int(pred[t]),'probabilities':p[t].tolist()} for t in a['metadata']['boundary_steps']]})
 failures=[]
 for name in ['expert_232','test_overpick1197','test_early1007']:
  ep=load_episode(name);probs=predict_sequence(model,ep['features'],ep['states'],device);pred=probs.argmax(-1);count=ep['counts']
  failures.append({'name':name,'state_shape':list(ep['states'].shape),'feature_shape':list(ep['features'].shape),'features_finite':bool(np.isfinite(ep['features']).all()),'states_finite':bool(np.isfinite(ep['states']).all()),
   'normalized_state_min':ep['states'].min(0).tolist(),'normalized_state_max':ep['states'].max(0).tolist(),
   'true_count_transitions':[{'t':int(t),'before':int(count[t-1]),'after':int(count[t])} for t in np.flatnonzero(np.diff(count))+1],
   'predicted_count_transitions':[{'t':int(t),'before':int(pred[t-1]),'after':int(pred[t])} for t in np.flatnonzero(np.diff(pred))+1]})
 result={'checkpoint':selected,'optimizer_updates':0,'test_results_used_for_training':False,'training_fit':rows,'memory_controls':probes,'hybrid_input_diagnostic':factor,'failure_details':failures,
 'interpretation':'Hybrid visual/state inputs are out of distribution and local sensitivity probes, not a valid deployed-policy score or proof of a training cause. Equal-length padding is an input-history intervention, not a physical pause. Cleared histories lack the count information and have no unique correct count.'}
 (R/'count_failure_diagnosis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()

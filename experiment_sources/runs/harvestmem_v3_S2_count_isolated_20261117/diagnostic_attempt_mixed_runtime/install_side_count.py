"""Observational reader: the frozen actor's inputs, RNG and output actions are unchanged."""
import hashlib,json
import numpy as np
import torch
from side_count import SideCount,normalize
from memory_management import event_keyframes as ek

def install(policy,checkpoint):
 model=SideCount().to('cuda:0').eval()
 model.load_state_dict(torch.load(checkpoint,map_location='cuda:0',weights_only=True)['model'])
 for p in model.parameters():p.requires_grad_(False)
 original_reset=policy.reset;original_add=policy.add_buffer;original_prepare=policy._prepare_history;original_infer=policy.infer
 state={}
 def clear():state.update(hidden=None,previous=None,seen=0,probabilities=None,audit=None,all_probabilities=[])
 clear()
 def reset():
  result=original_reset();clear();return result
 @torch.inference_mode()
 def add(obs):
  result=original_add(obs);start=state['seen'];end=int(policy.step_idx)+1
  assert end-start==len(obs['state'])
  feature=np.stack([np.asarray(policy.mem_buffer._history_feats[t]['image_emb_4x4'],np.float32)[0] for t in range(start,end)])
  feat=torch.as_tensor(feature,device='cuda:0')[None];q=torch.as_tensor(normalize(obs['state']),device='cuda:0')[None]
  logits,state['hidden'],state['previous']=model(feat,q,state['hidden'],state['previous'])
  probs=logits[0].softmax(-1).cpu().numpy();state['probabilities']=probs[-1];state['seen']=end;state['all_probabilities'].extend(probs.tolist())
  return result
 def prepare(inputs):
  out=original_prepare(inputs);t=int(policy.step_idx)
  ids,_=ek.select(np.full(t+1,10.),t,ek.KeyframeConfig(frames=32,events=0))
  state['audit']={'mode':'normal','variant':0,'current_step':t,'source_frames':list(map(int,ids)),
   'image_sha256':hashlib.sha256(np.asarray(out['static_image_emb']).tobytes()).hexdigest(),
   'position_sha256':hashlib.sha256(np.asarray(out['static_pos_emb']).tobytes()).hexdigest(),
   'current_input_sha256':hashlib.sha256(b''.join(np.asarray(inputs[k]).tobytes() for k in ['observation/image','observation/wrist_image','observation/state'])).hexdigest(),
   'no_ground_truth_used':True,'no_physical_pause':True,'count_observed_frames':state['seen'],'count_changes_actor_actions':False}
  return out
 def infer(obs):
  result=original_infer(obs);assert state['seen']==int(policy.step_idx)+1
  result['memory_audit']=state['audit'];p=state['probabilities'];result['count_readout']={'prediction':int(p.argmax()),'probabilities':p.tolist()}
  return result
 policy.reset=reset;policy.add_buffer=add;policy._prepare_history=prepare;policy.infer=infer
 policy.side_count_state=state

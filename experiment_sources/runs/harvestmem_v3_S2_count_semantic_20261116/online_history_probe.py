"""Read-only count diagnostics and observable history-density perturbation, never physical pauses."""
import json,hashlib
import numpy as np
import jax
import jax.numpy as jnp
from openpi.shared import nnx_utils
from mme_vla_suite.shared.mem_buffer import MemoryBuffer
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from count_extension import history_indices

def install(policy,control_path,sampling):
 original_reset=policy.reset;original_add=policy.add_buffer;original_history=policy._prepare_history
 original_transform=policy._input_transform;original_infer=policy.infer
 state={'static':[],'last_image':None,'last_state':None,'mode':'normal','variant':0,'audit':None,'model_inputs':None}
 count_fn=nnx_utils.module_jit(policy._model.count_logits) if sampling['temporal_index']=='order' and hasattr(policy._model,'count_logits') else None
 def reset():
  control=json.loads(control_path.read_text());assert control['mode'] in ('normal','density')
  state.update(static=[],last_image=None,last_state=None,mode=control['mode'],variant=control.get('variant',11),audit=None,model_inputs=None)
  return original_reset()
 def add(obs):
  images=np.asarray(obs['images']);states=np.asarray(obs['state'])
  for image,q in zip(images,states):
   image=image[0].astype(np.float32)
   stationary=state['last_image'] is not None and np.max(abs(q-state['last_state']))<.002 and np.mean(abs(image-state['last_image']))<.5
   state['static'].append(bool(stationary));state['last_image']=image.copy();state['last_state']=np.asarray(q).copy()
  result=original_add(obs)
  assert len(state['static'])==policy.step_idx+1,(len(state['static']),policy.step_idx)
  return result
 def prepare(inputs):
  out=original_history(inputs);t=int(policy.step_idx);native_ids=history_indices(t,np.asarray(state['static']),0)
  ids=native_ids
  if state['mode']=='density':
   ids=history_indices(t,np.asarray(state['static']),state['variant']);buffer=policy.mem_buffer;feats={}
   for rank,source in enumerate(ids):
    item=dict(buffer._history_feats[int(source)])
    if sampling['temporal_index']=='order':item['pos_emb_4x4']=buffer.pos_emb_dict['4x4'][rank:rank+1]
    feats[rank]=item
   img,pos,q,mask=MemoryBuffer._prepare_frame_sampling(buffer,feats,list(range(len(ids))),512,16)
   out.update(static_image_emb=img,static_pos_emb=pos,static_state_emb=policy._normalize_state(q),static_mask=mask)
  assert ids[0]==0 and ids[-1]==t and np.all(np.diff(ids)>=0)
  state['audit']={'mode':state['mode'],'variant':state['variant'] if state['mode']=='density' else 0,'current_step':t,
   'source_frames':ids.tolist(),'unique_frames':len(set(ids.tolist())),'stationary_frames_so_far':sum(state['static']),
   'image_sha256':hashlib.sha256(np.asarray(out['static_image_emb']).tobytes()).hexdigest(),
   'position_sha256':hashlib.sha256(np.asarray(out['static_pos_emb']).tobytes()).hexdigest(),
   'current_input_sha256':hashlib.sha256(b''.join(np.asarray(inputs[k]).tobytes() for k in ['observation/image','observation/wrist_image','observation/state'])).hexdigest(),
   'no_physical_pause':True,'no_ground_truth_used':True}
  return out
 def transform(inputs):
  out=original_transform(inputs)
  if count_fn is not None:state['model_inputs']={k:out[k] for k in ['static_image_emb','static_pos_emb','static_state_emb','static_mask']}
  return out
 def infer(obs):
  result=original_infer(obs)
  result['memory_audit']=state['audit']
  if count_fn is not None:
   memory={k:jnp.asarray(v)[None,...] for k,v in state['model_inputs'].items()}
   count_obs=HistAugObservation(images={},image_masks={},state=jnp.zeros((1,32)),**memory)
   logits=np.asarray(count_fn(count_obs))[0];result['count_readout']={'prediction':int(logits.argmax()),'probabilities':np.asarray(jax.nn.softmax(jnp.asarray(logits))).tolist()}
  return result
 policy.reset=reset;policy.add_buffer=add;policy._prepare_history=prepare;policy._input_transform=transform;policy.infer=infer

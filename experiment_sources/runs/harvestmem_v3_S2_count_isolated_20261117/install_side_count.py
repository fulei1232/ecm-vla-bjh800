"""Observational reader: the frozen actor's inputs, RNG and output actions are unchanged."""
import hashlib,json
import numpy as np
import multiprocessing,atexit,os
from memory_management import event_keyframes as ek

def count_worker(connection,checkpoint):
 # Keep Torch/CUDA runtime loading out of the actor server entirely.
 os.environ['CUDA_VISIBLE_DEVICES']=''
 import torch
 from side_count import SideCount,normalize
 torch.set_num_threads(2);model=SideCount().eval()
 model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'])
 hidden=previous=None;connection.send({'ready':True,'device':'cpu','pid':os.getpid()})
 with torch.inference_mode():
  while True:
   message=connection.recv()
   if message[0]=='reset':hidden=previous=None;connection.send(True)
   elif message[0]=='add':
    features,states=message[1:]
    logits,hidden,previous=model(torch.from_numpy(features)[None],torch.from_numpy(normalize(states))[None],hidden,previous)
    connection.send(logits[0].softmax(-1).numpy())
   else:raise ValueError(message[0])

def install(policy,checkpoint):
 ctx=multiprocessing.get_context('spawn');connection,child=ctx.Pipe()
 process=ctx.Process(target=count_worker,args=(child,checkpoint),daemon=True);process.start();child.close()
 def receive():
  assert connection.poll(60),'independent count process timed out'
  return connection.recv()
 assert receive()['ready']
 def cleanup():
  if process.is_alive():process.terminate();process.join(timeout=5)
 atexit.register(cleanup)
 original_reset=policy.reset;original_add=policy.add_buffer;original_prepare=policy._prepare_history;original_infer=policy.infer
 state={}
 def clear():state.update(hidden=None,previous=None,seen=0,probabilities=None,audit=None,all_probabilities=[])
 clear()
 def reset():
  result=original_reset();connection.send(('reset',));assert receive();clear();return result
 def add(obs):
  result=original_add(obs);start=state['seen'];end=int(policy.step_idx)+1
  assert end-start==len(obs['state'])
  feature=np.stack([np.asarray(policy.mem_buffer._history_feats[t]['image_emb_4x4'],np.float32)[0] for t in range(start,end)])
  connection.send(('add',feature,np.asarray(obs['state'],np.float32)));probs=receive();state['probabilities']=probs[-1];state['seen']=end;state['all_probabilities'].extend(probs.tolist())
  return result
 def prepare(inputs):
  out=original_prepare(inputs);t=int(policy.step_idx)
  ids,_=ek.select(np.full(t+1,10.),t,ek.KeyframeConfig(frames=32,events=0))
  state['audit']={'mode':'normal','variant':0,'current_step':t,'source_frames':list(map(int,ids)),
   'image_sha256':hashlib.sha256(np.asarray(out['static_image_emb']).tobytes()).hexdigest(),
   'position_sha256':hashlib.sha256(np.asarray(out['static_pos_emb']).tobytes()).hexdigest(),
   'current_input_sha256':hashlib.sha256(b''.join(np.asarray(inputs[k]).tobytes() for k in ['observation/image','observation/wrist_image','observation/state'])).hexdigest(),
   'no_ground_truth_used':True,'no_physical_pause':True,'count_observed_frames':state['seen'],'count_changes_actor_actions':False,'count_process_pid':process.pid,'count_inference_device':'cpu'}
  return out
 def infer(obs):
  result=original_infer(obs);assert state['seen']==int(policy.step_idx)+1
  result['memory_audit']=state['audit'];p=state['probabilities'];result['count_readout']={'prediction':int(p.argmax()),'probabilities':p.tolist()}
  return result
 policy.reset=reset;policy.add_buffer=add;policy._prepare_history=prepare;policy.infer=infer
 policy.side_count_state=state

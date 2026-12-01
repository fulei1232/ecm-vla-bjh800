"""Exact first-four comparison on an existing successful frozen-actor trajectory."""
import hashlib,json
import numpy as np
import jax
from settings import *
from eval_checkpoint import load_policy
from probe_factors import digest_model
from memory_management import event_keyframes as ek
from install_event_reader import install
from event_model import EventReader,load_episode,predict,decode
import torch

def main():
 policy,_=load_policy(FROZEN);before=digest_model(policy._model)
 seed=87;original=policy.infer
 def infer(obs):
  policy._rng=jax.random.key(seed);return original(obs)
 policy.infer=infer
 original_reset=policy.reset
 def reset():
  original_reset()
  def indices(t,*args):return ek.select(np.full(int(t)+1,10.),int(t),ek.KeyframeConfig(frames=32,events=0))[0]
  policy.mem_buffer.get_frame_sampling_indices=indices
 policy.reset=reset
 selected=json.loads((R/'selected_event.json').read_text());install(policy,selected['checkpoint'],selected['threshold']);policy.reset()
 dest=R/'data/test_reference87';raw=dict(np.load(dest/'raw.npz'));state=np.load(dest/'states.npy')
 source=OLD/'closed_loop/frozen/normal/seed87'
 recs=[json.loads(x) for x in (source/'filter_trace.jsonl').read_text().splitlines()]
 prompt=json.loads((source/'result.json').read_text())['instruction'].lower();rows=[]
 for record in recs:
  t=record['memory_audit']['current_step'];start=0 if t==30 else t-3
  policy.add_buffer({'images':raw['image'][start:t+1,None],'state':state[start:t+1],'exec_start_idx':30})
  out=policy.infer({'observation/image':raw['image'][t],'observation/wrist_image':raw['wrist_image'][t],'observation/state':state[t],'prompt':prompt})
  actions=np.asarray(out['actions'])[:4];ref=np.asarray(record['raw_actions'])
  row={'t':t,'max_first4_joint_error':float(abs(actions[:,:7]-ref[:,:7]).max()),'gripper_signs_identical':bool(np.array_equal(actions[:,7]>0,ref[:,7]>0)),
   'actor_input_hashes_identical':all(out['memory_audit'][k]==record['memory_audit'][k] for k in ['current_input_sha256','image_sha256','position_sha256']),
   'count_readout':out['count_readout']};rows.append(row)
  assert row['max_first4_joint_error']<=1e-6 and row['gripper_signs_identical'] and row['actor_input_hashes_identical'],row
  print('parity',t,flush=True)
 # Compare live recurrent inference to the offline cached-feature path, not just random inputs.
 ep=load_episode('test_reference87');model=EventReader().cuda().eval();model.load_state_dict(torch.load(selected['checkpoint'],map_location='cuda',weights_only=True)['model'])
 live=np.asarray(policy.side_count_state['all_probabilities']);offline=predict(model,ep['features'][:len(live)],ep['states'][:len(live)],'cuda')
 err=float(abs(live-offline).max())
 offline_counts,_=decode(offline,state[:len(live)],selected['threshold']);live_counts=np.asarray(policy.side_count_state['all_counts'])
 assert before==digest_model(policy._model)
 result={'passed':True,'queries':len(rows),'first4_actions_checked':4*len(rows),'max_first4_joint_error':max(x['max_first4_joint_error'] for x in rows),
  'actor_parameter_hash':before,'actor_parameters_unchanged':True,'live_offline_count_max_probability_error':err,'live_offline_count_predictions_identical':bool(np.array_equal(live_counts,offline_counts)),'rows':rows}
 result['passed']=err<1e-4 and result['live_offline_count_predictions_identical']
 (R/'first4_parity.json').write_text(json.dumps(result,indent=2))
 assert result['passed'],result['live_offline_count_max_probability_error']
 print('parity_complete',err,flush=True)
if __name__=='__main__':main()

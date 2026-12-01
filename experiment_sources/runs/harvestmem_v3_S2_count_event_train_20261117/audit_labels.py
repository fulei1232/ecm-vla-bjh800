import hashlib,json
from pathlib import Path
import numpy as np
from settings import *
from event_model import event_targets,EventCounter,decode,self_check,repeat_indices

def main():
 pre=json.loads((R/'preflight.json').read_text());assert pre['passed'];rows=[];calibration=[]
 for meta in json.loads((R/'dataset_manifest.json').read_text()):
  name=meta['name'];p=R/'data'/name;counts=np.load(p/'counts.npy').astype(int);q=np.load(p/'states.npy');static=np.load(p/'static.npy')
  source=Path(meta['source']);gt=json.loads((source/'gt.json').read_text()) if name.startswith('expert_') else [json.loads(x) for x in (source/'trace.jsonl').read_text().splitlines()]
  physical=np.asarray([sum(f['in_basket'] and f['present'] and not f['wind_detached'] for f in g['fruits']) for g in gt]);assert np.array_equal(physical,counts) and counts[0]==0
  if meta['split']=='train':
   previous=0
   for t in np.flatnonzero(np.diff(counts)>0)+1:
    calibration.append({'name':name,'event_t':int(t),'minimum_gripper_before_entry':float(q[previous:t+1,7].min()),'gripper_at_entry':float(q[t,7])});previous=t+1
  audits=[]
  for variant in [0,11,23]:
   ids,last=repeat_indices(static,variant);targets=event_targets(counts[ids]);probs=np.eye(3)[targets];pred,writes=decode(probs,q[ids]);assert np.array_equal(pred,counts[ids]),(name,variant,'writer drops a true event')
   assert len(writes)==int(np.count_nonzero(np.diff(counts)))
   assert [int(ids[w['expanded_t']]) for w in writes]==(np.flatnonzero(np.diff(counts))+1).tolist()
   audits.append({'variant':variant,'expanded_frames':len(ids),'supervised_event_pulses':int(np.sum(targets!=0)),'oracle_pulse_writer_counts_exact':True})
  rows.append({'name':name,'split':meta['split'],'frames':len(counts),'entries':(np.flatnonzero(np.diff(counts)>0)+1).tolist(),'removals':(np.flatnonzero(np.diff(counts)<0)+1).tolist(),'label_mismatches':0,'counts_sha256':hashlib.sha256(counts.tobytes()).hexdigest(),'variants':audits})
 for name in ['expert_232','test_overpick1197']:assert name in pre['splits']['test'] and name not in pre['splits']['train']
 assert {'train_hold7','train_hold37'}<=set(pre['splits']['train'])
 assert max(x['minimum_gripper_before_entry'] for x in calibration)<.03<.035<min(x['gripper_at_entry'] for x in calibration)
 (R/'gripper_gate_training_calibration.json').write_text(json.dumps({'training_only':True,'close_threshold':.03,'open_threshold':.035,'rows':calibration,'reason':'Holding a fruit prevents full finger closure; old0.025m candidate blocked valid events before training and was rejected.'},indent=2))
 checks=self_check();result={'passed':True,'unit_tests':checks,'rows':rows,'truth_used_only_for_label_audit_not_inference':True,'removal_recognition_supported_by_examples':any(x['removals'] for x in rows),'training_entry_events':sum(len(x['entries']) for x in rows if x['split']=='train'),'interpretation':'Perfect oracle pulses test register correctness only; not learned recognition performance.'}
 (R/'label_and_writer_audit.json').write_text(json.dumps(result,indent=2));print('audit_passed',result['training_entry_events'],checks,flush=True)
if __name__=='__main__':main()

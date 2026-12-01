import json
from pathlib import Path
import numpy as np
from settings import R

def main():
 out=[]
 for name in ['expert_232','test_overpick1197','test_reference87','test_hold1007']:
  p=json.loads((R/f'predictions/{name}_v0.json').read_text());probs=np.asarray(p['event_probabilities']);q=np.load(R/'data'/name/'states.npy')[:,7];c=np.asarray(p['true_counts'])
  for event_t in np.flatnonzero(np.diff(c))+1:
   t=int(event_t);start=max(0,t-12);end=min(len(c),t+13);peak=int(start+int(probs[start:end,1].argmax()));eligible=(q>=.035)&(probs.argmax(-1)==1)&(probs[:,1]>=.5)
   out.append({'name':name,'true_event_t':t,'peak_event_probability':float(probs[peak,1]),'peak_t':peak,'peak_gripper':float(q[peak]),'eligible_high_predictions_near_event':(np.flatnonzero(eligible[start:end])+start).tolist(),
    'minimum_gripper_before_event':float(q[:t+1].min()),'window':[{'t':i,'event_probability':float(probs[i,1]),'gripper':float(q[i]),'actual_count':int(c[i]),'predicted_count':p['predictions'][i]} for i in range(start,end)]})
 (R/'failure_timing_diagnosis.json').write_text(json.dumps(out,indent=2))
 result=[];event_test=json.loads((R/'event_test.json').read_text());baseline=json.loads((R/'baseline_test.json').read_text())
 for row in event_test['rows']:
  old=next(x for x in baseline['rows'] if x['name']==row['name'] and x['variant']==row['variant'])
  # Diagnostic pairing distinguishes slightly early writes from genuinely absent writes; it does not change the strict gate.
  actual=row['event_audit']['true_events'];writes=row['event_audit']['predicted_events'];unused=set(range(len(actual)));early=[];ontime=[];false=[]
  for w in writes:
   eligible=[i for i in unused if actual[i]['delta']==w['delta'] and abs(w['source_t']-actual[i]['t'])<=12]
   if not eligible:false.append(w);continue
   j=min(eligible,key=lambda i:abs(w['source_t']-actual[i]['t']));unused.remove(j);a={'true_t':actual[j]['t'],'write_t':w['source_t'],'offset':w['source_t']-actual[j]['t']};(early if a['offset']<0 else ontime).append(a)
  result.append({'name':row['name'],'variant':row['variant'],'old_query_accuracy':old['query_accuracy'],'new_query_accuracy':row['query_accuracy'],'old_ready_accuracy':old['ready_accuracy'],'new_ready_accuracy':row['ready_accuracy'],
   'old_spurious_decreases':old['spurious_count_decreases'],'new_spurious_decreases':row['spurious_count_decreases'],'early_writes':early,'non_early_matches':ontime,'true_events_with_no_nearby_write':[actual[i] for i in sorted(unused)],'unmatched_writes':false})
 (R/'comparison_summary.json').write_text(json.dumps({'rows':result,'strict_event_gate_unchanged':True,'timing_pairing_window_for_diagnosis_only':12},indent=2))
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()

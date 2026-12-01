"""Validation-only selection, locked before held-out and frozen-baseline evaluation."""
import argparse,json,os,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import ExitStack
import numpy as np
import torch
from settings import *
from event_model import *
from event_eval import evaluate_split,selection_score
from prepare import occupy_unused

def load_candidate(device):
 selected=json.loads((R/'selected_event.json').read_text());model=EventReader().to(device).eval();model.load_state_dict(torch.load(selected['checkpoint'],map_location=device,weights_only=True)['model']);return model,selected

def baseline(names,device):
 from side_count import SideCount,predict_sequence,evaluate_episode
 from evaluate_count import pairs
 model=SideCount().to(device).eval();model.load_state_dict(torch.load(BASE/'count_checkpoints/step800.pt',map_location=device,weights_only=True)['model']);rows=[];pair_rows=[]
 dest=R/'baseline_predictions';dest.mkdir(exist_ok=True)
 for name in names:
  ep=load_episode(name)
  for variant in [0,11,23]:
   row=evaluate_episode(model,ep,variant,device,return_arrays=True);(dest/f'{name}_v{variant}.json').write_text(json.dumps(row));pred=np.asarray(row['predictions']);counts=ep['counts']
   writes=[{'expanded_t':int(t),'delta':int(pred[t]-pred[t-1])} for t in np.flatnonzero(np.diff(pred))+1]
   row['event_audit']=compare_events(writes,counts,np.arange(len(pred)))
   row['spurious_count_decreases']=int(np.sum((np.diff(pred)<0)&(np.diff(counts)>=0)))
   row={k:v for k,v in row.items() if k not in ['predictions','true_counts','probabilities']};rows.append(row)
  if ep['metadata'].get('pair_valid'):pair_rows.extend([{'name':name,**row} for row in pairs(model,ep,device)])
 return {'rows':rows,'pair_rows':pair_rows,'count_only_gate':count_gate(rows),'checkpoint':str(BASE/'count_checkpoints/step800.pt'),'trained_this_run':False}

def worker(job):
 torch.set_num_threads(2);device='cuda:0';pre=json.loads((R/'preflight.json').read_text())
 if job=='event_test':
  model,selected=load_candidate(device);result=evaluate_split(model,pre['splits']['test'],device,[selected['threshold']],save_predictions=True)[selected['threshold']]
 elif job.startswith('baseline_'):result=baseline(pre['splits'][job.removeprefix('baseline_')],device)
 else:
  model,selected=load_candidate(device);rows=[];streaming=[]
  for name in pre['splits']['train']:
   ep=load_episode(name);ids,last=repeat_indices(ep['static'],0);p=predict(model,ep['features'],ep['states'],device);rows.append(metrics(ep,0,p,ids,last,selected['threshold']))
  for name in ['test_reference87','test_overpick1197']:
   ep=load_episode(name);raw=np.load(R/'data'/name/'states.npy');full=predict(model,ep['features'],ep['states'],device,128);small=predict(model,ep['features'],ep['states'],device,4)
   err=float(abs(full-small).max());ca,wa=decode(full,raw,selected['threshold']);cb,wb=decode(small,raw,selected['threshold']);assert err<1e-4 and np.array_equal(ca,cb)
   cpu=model.to('cpu');cp=predict(cpu,ep['features'],ep['states'],'cpu',4);cc,wc=decode(cp,raw,selected['threshold']);cpuerr=float(abs(cp-full).max());assert cpuerr<1e-4 and np.array_equal(ca,cc);model.to(device)
   streaming.append({'name':name,'gpu_streaming_max_probability_error':err,'cpu_gpu_max_probability_error':cpuerr,'counts_identical':True,'writes_identical':[(w['expanded_t'],w['delta']) for w in wa]==[(w['expanded_t'],w['delta']) for w in wc]})
  result={'training_fit':rows,'training_gate':gate(rows),'streaming_checks':streaming,'actor_loaded':False,'optimizer_updates':0}
 (R/f'{job}.json').write_text(json.dumps(result,indent=2));print(job,'done',flush=True)

def run(gpu,job):
 with (R/f'logs/{job}.log').open('w') as log:subprocess.run([PY,'-u',str(R/'evaluate_event.py'),'--job',job],env={**environment(),'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
 return json.loads((R/f'{job}.json').read_text())

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--job');args=parser.parse_args()
 if args.job:return worker(args.job)
 assert json.loads((R/'training_complete.json').read_text())['updates']==800
 val=json.loads((R/'validation.json').read_text());candidates=[]
 for step,thresholds in val.items():
  for threshold,result in thresholds.items():candidates.append((selection_score(result)+[-int(step),-float(threshold)],int(step),float(threshold),result))
 score,step,threshold,result=max(candidates,key=lambda x:x[0]);selected={'checkpoint':str(R/f'checkpoints/step{step}.pt'),'step':step,'threshold':threshold,'validation_gate':result['gate'],'validation_score':score,'selection_used_test':False}
 assert not (R/'selected_event.json').exists();(R/'selected_event.json').write_text(json.dumps(selected,indent=2))
 outputs={};jobs=['event_test','baseline_test','baseline_validation','training_and_streaming']
 with ExitStack() as reservations,ThreadPoolExecutor(max_workers=4) as pool:
  futures={pool.submit(run,i,job):(i,job) for i,job in enumerate(jobs)}
  for j,f in enumerate(as_completed(futures)):
   gpu,job=futures[f];outputs[job]=f.result()
   if j<3:reservations.enter_context(occupy_unused(str(gpu)))
 stream=all(x['counts_identical'] and x['writes_identical'] for x in outputs['training_and_streaming']['streaming_checks'])
 gate={'passed':result['gate']['passed'] and outputs['event_test']['gate']['passed'] and stream,'selected':selected,'validation_gate':result['gate'],'test_gate':outputs['event_test']['gate'],'streaming_passed':stream,'closed_loop_status':'eligible' if result['gate']['passed'] and outputs['event_test']['gate']['passed'] and stream else 'not_run_offline_gate_failed','actor_updates':0,'adapter_connected':False}
 (R/'offline_gate.json').write_text(json.dumps(gate,indent=2));print('OFFLINE_GATE',json.dumps(gate),flush=True)
if __name__=='__main__':main()

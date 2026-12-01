"""Validation-only model selection followed once by untouched trajectory evaluation."""
import argparse,json,os,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import ExitStack
import numpy as np
import torch
from settings import *
from side_count import *
from prepare import occupy_unused

def pairs(model,episode,device):
 assert episode['metadata']['pair_valid']
 boundaries=episode['metadata']['boundary_steps'];rows=[]
 for current in boundaries:
  for donor in boundaries:
   for variant in [0,11,23]:
    ids,_=repeat_indices(episode['static'][:donor+1],variant)
    features=np.array(episode['features'][ids]);states=episode['states'][ids].copy()
    features[ids==donor]=episode['features'][current];states[ids==donor]=episode['states'][current]
    p=predict_sequence(model,features,states,device)[-1]
    rows.append({'current_t':current,'history_t':donor,'variant':variant,'count':int(episode['counts'][donor]),'prediction':int(p.argmax()),'probabilities':p.tolist()})
 return rows

def worker(step,split):
 device='cuda:0';torch.set_num_threads(2);model=SideCount().to(device).eval()
 model.load_state_dict(torch.load(R/f'count_checkpoints/step{step}.pt',map_location=device,weights_only=True)['model'])
 names=[x['name'] for x in json.loads((R/'dataset_manifest.json').read_text()) if x['split']==split]
 rows=[];pair_rows=[]
 for name in names:
  episode=load_episode(name)
  for variant in [0,11,23]:
   row=evaluate_episode(model,episode,variant,device,return_arrays=split=='test')
   if split=='test':
    dest=R/'count_predictions';dest.mkdir(exist_ok=True)
    (dest/f'{name}_v{variant}.json').write_text(json.dumps(row))
    row={k:v for k,v in row.items() if k not in ('probabilities','predictions','true_counts')}
   rows.append(row)
  if episode['metadata'].get('pair_valid'):pair_rows.extend([{'name':name,**x} for x in pairs(model,episode,device)])
 gate=count_gate(rows);gate['checks']['matched_history_pairs']=bool(pair_rows) and all(x['prediction']==x['count'] for x in pair_rows);gate['passed']=all(gate['checks'].values())
 result={'step':step,'split':split,'rows':rows,'pair_rows':pair_rows,'gate':gate}
 (R/f'count_{split}_step{step}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

def run(gpu,step,split):
 with (R/f'logs/count_{split}_{step}.log').open('w') as log:
  subprocess.run([PY,'-u',str(R/'evaluate_count.py'),'--step',str(step),'--split',split],env={**environment(),'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=log,stderr=subprocess.STDOUT,check=True)
 return json.loads((R/f'count_{split}_step{step}.json').read_text())

def main():
 p=argparse.ArgumentParser();p.add_argument('--step',type=int);p.add_argument('--split');a=p.parse_args()
 if a.step is not None:return worker(a.step,a.split)
 candidates=[]
 with ExitStack() as reservations,ThreadPoolExecutor(max_workers=4) as pool:
  fs={pool.submit(run,gpu,step,'validation'):gpu for gpu,step in enumerate([100,200,400,800])}
  for i,f in enumerate(as_completed(fs)):
   candidates.append(f.result())
   if i<3:reservations.enter_context(occupy_unused(str(fs[f])))
 def score(r):
  metrics=[v for x in r['rows'] for v in [x['query_accuracy'],x['minimum_class_recall'],x['ready_accuracy']]]
  metrics=[x for x in metrics if x is not None];metrics+=[np.mean([x['count']==x['prediction'] for x in r['pair_rows']])]
  return (r['gate']['passed'],min(metrics),np.mean([x['query_accuracy'] for x in r['rows']]),-r['step'])
 chosen=max(candidates,key=score);selection={'step':chosen['step'],'checkpoint':str(R/f"count_checkpoints/step{chosen['step']}.pt"),'validation_gate':chosen['gate'],'selection_used_test':False}
 if (R/'selected_count.json').exists():
  assert json.loads((R/'selected_count.json').read_text())['step']==selection['step'],'Precision revalidation must not reselect using test results'
 (R/'selected_count.json').write_text(json.dumps(selection,indent=2))
 with occupy_unused('1,2,3'):test=run(0,chosen['step'],'test')
 gate={'passed':chosen['gate']['passed'] and test['gate']['passed'],'selection':selection,'validation':chosen,'test':test}
 (R/'count_offline_gate.json').write_text(json.dumps(gate,indent=2))
 stage={'passed':False,'count_offline_passed':gate['passed'],'reason':'Frozen execution parity and native closed loop still pending','adapter_connected':False}
 if (R/'closed_loop_results.json').exists():
  closed=json.loads((R/'closed_loop_results.json').read_text());stage={'passed':gate['passed'] and closed['execution_gate'] and closed['count_closed_gate'],'count_offline_passed':gate['passed'],'execution_passed':closed['execution_gate'],'count_closed_passed':closed['count_closed_gate'],'adapter_connected':False}
 (R/'count_stage_gate.json').write_text(json.dumps(stage,indent=2))
 print('offline_gate',gate['passed'],test['gate'],flush=True)
if __name__=='__main__':main()

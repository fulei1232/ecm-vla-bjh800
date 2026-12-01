import json
import numpy as np
from settings import R
from event_model import *

def pair_checks(model,ep,device,threshold):
 assert ep['metadata']['pair_valid'];bounds=ep['metadata']['boundary_steps'];raw=np.load(R/'data'/ep['name']/'states.npy');rows=[]
 for current in bounds:
  for donor in bounds:
   for variant in [0,11,23]:
    ids,_=repeat_indices(ep['static'][:donor+1],variant);f=np.array(ep['features'][ids]);q=ep['states'][ids].copy();rq=raw[ids].copy()
    f[ids==donor]=ep['features'][current];q[ids==donor]=ep['states'][current];rq[ids==donor]=raw[current]
    p=predict(model,f,q,device);counts,writes=decode(p,rq,threshold)
    rows.append({'name':ep['name'],'current_t':current,'history_t':donor,'variant':variant,'count':int(ep['counts'][donor]),'prediction':int(counts[-1]),'writes':writes})
 return rows

def evaluate_split(model,names,device,thresholds,include_pairs=True,save_predictions=False):
 results={float(v):{'rows':[],'pair_rows':[]} for v in thresholds}
 for name in names:
  ep=load_episode(name)
  for variant in [0,11,23]:
   ids,last=repeat_indices(ep['static'],variant);p=predict(model,ep['features'][ids],ep['states'][ids],device)
   for threshold in thresholds:
    row=metrics(ep,variant,p,ids,last,threshold,arrays=save_predictions)
    if save_predictions:
     out=R/'predictions';out.mkdir(exist_ok=True);(out/f'{name}_v{variant}.json').write_text(json.dumps(row))
     row={k:v for k,v in row.items() if k not in ('predictions','true_counts','event_probabilities','all_expanded_writes')}
    results[float(threshold)]['rows'].append(row)
  if include_pairs and ep['metadata'].get('pair_valid'):
   for threshold in thresholds:results[float(threshold)]['pair_rows'].extend(pair_checks(model,ep,device,threshold))
 for threshold,result in results.items():result['gate']=gate(result['rows'],result['pair_rows'] if include_pairs else None)
 return results

def selection_score(result):
 rows=result['rows']
 # Every episode matters, including long all-zero failures; do not use a pooled-frame score.
 values=[v for x in rows for v in (x['query_accuracy'],x['minimum_class_recall'],x['ready_accuracy']) if v is not None]
 pairs=result['pair_rows']
 if pairs:values.append(float(np.mean([x['count']==x['prediction'] for x in pairs])))
 tp=sum(len(x['event_audit']['matches']) for x in rows);fp=sum(len(x['event_audit']['false_or_early_or_duplicate']) for x in rows);fn=sum(len(x['event_audit']['missed']) for x in rows)
 f1=2*tp/max(2*tp+fp+fn,1)
 return [int(result['gate']['passed']),min(values),f1,float(np.mean([x['query_accuracy'] for x in rows]))]

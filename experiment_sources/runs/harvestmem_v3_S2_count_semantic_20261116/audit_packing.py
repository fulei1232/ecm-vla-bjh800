"""Compare experiment packing numerically with the native history packer and audit semantic coverage."""
import json
import numpy as np
from count_extension import *
from memory_management.policy_adapter import pack_frame_memory

def main():
 rows=[];coverage=[]
 for arm in ['control','count_aux']:
  spec=json.loads((RUN/f'{arm}.json').read_text());cfg=make_config(spec);dc=cfg.data.create(cfg.assets_dirs,cfg.model)
  ds=CountDataset(spec['dataset'],dc,None,20)
  for ep in [0,11,20,100,111,120]:
   meta,img,pos,state,count,static=ds.episode(ep);gt=json.loads((RUN/f'episodes/{ep}/gt.json').read_text())
   for t in [30,*meta['boundary_steps'],meta['frames']-1]:
    ids=history_indices(t,static,0).tolist()
    feat={i:np.load(SOURCE/f'features/episode_{ep}/token_emb_{i}.npy',allow_pickle=True).item() for i in set(ids+list(range(32)))}
    expected=pack_frame_memory(ds.buffer,feat,ids,512,16,temporal_index=spec['temporal_index'],position_source=feat)
    expected=list(expected);expected[2]=((expected[2]-ds.norm.q01)/(ds.norm.q99-ds.norm.q01+1e-6)*2.-1.).astype(np.float32)
    actual=ds.pack(ep,t)
    errors={k:float(np.max(abs(actual[k].astype(np.float32)-v.astype(np.float32)))) for k,v in zip(['static_image_emb','static_pos_emb','static_state_emb','static_mask'],expected)}
    assert max(errors.values())<1e-6,(arm,ep,t,errors)
    rows.append({'arm':arm,'episode':ep,'t':t,'max_abs_errors':errors})
    if arm=='count_aux':
     for variant in [0,1,2,3,11,23]:
      ids=history_indices(t,static,variant)
      assert ids[0]==0 and ids[-1]==t and np.all(np.diff(ids)>=0)
      boundaries=[30,*meta['boundary_steps']]
      completed=[]
      for i in range(int(count[t])):
       selected=[int(x) for x in ids if boundaries[i]<=x<boundaries[i+1]]
       moving=[x for x in selected if not static[x]]
       completed.append({'cycle':i+1,'selected_frames':selected,'moving_frames':moving})
      coverage.append({'episode':ep,'t':t,'variant':variant,'count':int(count[t]),'unique_selected_frames':len(set(ids.tolist())),'completed_cycles':completed})
 report={'native_pack_parity_passed':True,'cases':rows,'coverage':coverage,
         'completed_cycle_without_moving_frame':[r for r in coverage if any(not x['moving_frames'] for x in r['completed_cycles'])]}
 (RUN/'packing_audit.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({'native_parity_cases':len(rows),'augmentation_cases':len(coverage),'missing_complete_cycles':len(report['completed_cycle_without_moving_frame'])}),flush=True)
if __name__=='__main__':main()

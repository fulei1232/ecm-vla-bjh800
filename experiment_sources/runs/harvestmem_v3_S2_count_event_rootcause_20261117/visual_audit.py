from pathlib import Path
import sys,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/media/fulei/fuleivla/ecm_vla');R=ROOT/'runs/harvestmem_v3_S2_count_event_train_20261117';D=ROOT/'runs/harvestmem_v3_S2_count_event_rootcause_20261117'
sys.path.insert(0,str(ROOT))
from fruit_picking.layout import BASKET_CENTER,BASKET_INNER_HALF,BASKET_HEIGHT
from fruit_picking.task_v2_spec import bounded_inside
rows=[]
for name in json.loads((D/'protocol.json').read_text())['allowed_episodes']:
 meta=json.loads((R/'data'/name/'metadata.json').read_text());p=Path(meta['source']);gt=json.loads((p/'gt.json').read_text()) if name.startswith('expert_') else [json.loads(s) for s in (p/'trace.jsonl').read_text().splitlines()]
 errors=[]
 for t,g in enumerate(gt):
  fruits=g['fruits'];inside=bounded_inside([f['pos'] for f in fruits],BASKET_CENTER,BASKET_INNER_HALF,BASKET_HEIGHT)
  for i,f in enumerate(fruits):
   if bool(inside[i] and f['present'])!=f['in_basket']:errors.append([t,i])
 assert not errors,(name,errors[:5])
 rows.append({'name':name,'frames':len(gt),'geometry_flag_mismatches':len(errors)})
(D/'geometry_audit.json').write_text(json.dumps({'basket_center':np.asarray(BASKET_CENTER).tolist(),'basket_half':BASKET_INNER_HALF,'basket_height':BASKET_HEIGHT,'rows':rows},indent=2))
fig,axes=plt.subplots(4,7,figsize=(18,11),layout='constrained')
for j,(name,times) in enumerate([('test_reference87',[145,153,158,161,162,165,169]),('expert_214',[138,145,150,153,154,157,161])]):
 meta=json.loads((R/'data'/name/'metadata.json').read_text());raw=np.load(meta['raw_source']);front=raw['image'];wrist=raw['wrist_image'];q=np.load(R/'data'/name/'states.npy');counts=np.load(R/'data'/name/'counts.npy');prob=json.loads((D/f'predictions/{name}_step200.json').read_text())['probabilities']
 for k,t in enumerate(times):
  axes[2*j,k].imshow(front[t]);axes[2*j,k].set_title(f'{name} t={t}\nADD={prob[t][1]:.3f}, count={counts[t]}',fontsize=9)
  axes[2*j+1,k].imshow(wrist[t]);axes[2*j+1,k].set_title(f'wrist; finger={q[t,7]:.4f}m',fontsize=9)
  axes[2*j,k].axis('off');axes[2*j+1,k].axis('off')
fig.suptitle('Recorded front/wrist observations (wrist is NOT an input to the current event head)',fontsize=16)
fig.savefig(D/'camera_alignment.png',dpi=130);plt.close(fig)
print('geometry_and_camera_audit_complete')

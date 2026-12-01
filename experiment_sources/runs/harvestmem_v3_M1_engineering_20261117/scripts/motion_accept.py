import json,sys
from pathlib import Path
from collections import Counter
import numpy as np,h5py
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117';sys.path[:0]=[str(ROOT/'src')]
from memory_management.count_decision import DecisionController
release=json.loads((OUT/'release_expert_replay.json').read_text());eps=json.loads((ROOT/'data/harvestmem_v3_dataset_20261110/meta/episodes.json').read_text());allrows=[]
for item in release:
 ep=eps[item['episode']];base=Path(ep['h5']).parent.parent;m=json.loads((base/f"ep{ep['train_episode']}_manifest.json").read_text());want={0}|{x['trigger'] for x in item['pairs']}|{x['trigger']+16 for x in item['pairs']}
 rows={t:json.loads(line) for t,line in enumerate((base/m['gt']).open()) if t in want}
 with h5py.File(ep['h5'],'r') as h:
  g=h[f"episode_{ep['h5_episode']}"];layout=json.loads(g['setup/layout_json'][()]);restq=np.asarray(g['timestep_0/obs/joint_state'])
  for ei,event in enumerate(item['pairs']):
   t=event['trigger'];t2=t+16;a,b=rows[t],rows[t2];c=DecisionController(layout['basket'],rows[0]['tcp_pos'],restq);c.phase='decision';c.window_start=t;c.window_tcp=np.asarray(a['tcp_pos']);c.last_t=t2-1;c.trigger.last_t=t2-1
   candidates=[(int(m['slot_of'][i]),f['pos']) for i,f in enumerate(b['fruits']) if f['present'] and not f['attached']]
   q=np.asarray(g[f'timestep_{t2}/obs/joint_state']);got=c.observe(t2,1,b['gripper_qpos'],b['tcp_pos'],q,candidates);expected='stop' if ei==len(item['pairs'])-1 else 'continue'
   allrows.append({'episode':item['episode'],'split':item['split'],'event':ei+1,'N':len(item['pairs']),'t':t,'t_eval':t2,'expected':expected,'observed':got['signal'],'correct':got['signal']==expected})
summary={s:{'events':sum(x['split']==s for x in allrows),'confusion':dict(Counter(x['expected']+'->'+str(x['observed']) for x in allrows if x['split']==s))} for s in ['train','holdout']}
(OUT/'motion_accept.json').write_text(json.dumps({'thresholds_frozen_before_read':True,'threshold_retunes':0,'scope':'fixed-window classification of expert motion, not model decision accuracy','summary':summary,'events':allrows},indent=2));print('MOTION_ACCEPT',summary,flush=True)

import json,hashlib,shutil,pickle
from pathlib import Path
import numpy as np
import ml_dtypes
import h5py
ROOT=Path('/media/fulei/fuleivla/ecm_vla');RUN=ROOT/'runs/harvestmem_v3_S2_count_semantic_20261116';SRC=ROOT/'data/harvestmem_v3_dataset_20261110'
def dump(path,x):path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(x,indent=2))
def main():
 audit=json.loads((RUN/'label_pair_audit.json').read_text());assert audit['passed']
 groups=[[] for _ in range(5)];ranges={};framechecks=0
 for meta in audit['episodes']:
  ep=meta['episode'];p=RUN/f'episodes/{ep}';raw=np.load(p/'raw.npz');n=meta['frames']
  states=raw['state'].copy()
  # Match native conversion: first gripper joint position (not a binary open/closed flag).
  with h5py.File(Path(meta['source'])/'demo.h5') as f:
   for t in range(n):states[t,7]=f[f'episode_{ep}/timestep_{t}/obs/gripper_state'][()][0]
  image=raw['image'];wrist=raw['wrist_image']
  static=np.zeros(n,bool)
  for t in range(1,n):
   static[t]=(np.max(abs(states[t]-states[t-1]))<.002 and max(np.mean(abs(image[t].astype(np.float32)-image[t-1])),np.mean(abs(wrist[t].astype(np.float32)-wrist[t-1])))<.5)
  np.save(p/'states.npy',states);np.save(p/'counts.npy',raw['count']);np.save(p/'static.npy',static)
  # Positional table is episode-independent; the first existing episode supplies the identical official rows.
  positions=[];features=[]
  for t in range(n):
   source_ep=ep if meta['split']=='train' else 20
   feat=np.load(SRC/f'features/episode_{source_ep}/token_emb_{min(t,352)}.npy',allow_pickle=True).item()
   if t>=353:
    feat=np.load(SRC/f'features/episode_120/token_emb_{t}.npy',allow_pickle=True).item() if t<361 else np.load(SRC/f'features/episode_24/token_emb_{t}.npy',allow_pickle=True).item()
   positions.append(np.asarray(feat['pos_emb_4x4'],np.float32)[0])
   if meta['split']=='train':
    assert np.allclose(feat['state_emb'],states[t],atol=1e-6),(ep,t,feat['state_emb'],states[t])
    features.append(np.asarray(feat['image_emb_4x4'],np.float32)[0])
  np.save(p/'positions.npy',np.asarray(positions))
  if meta['split']=='train':
   np.save(p/'features.npy',np.asarray(features));gt=json.loads((p/'gt.json').read_text())
   for t in range(30,n):
    with (SRC/f'data/{meta["first_source_sample"]+t-30}.pkl').open('rb') as f:s=pickle.load(f)
    assert np.array_equal(s['image'],image[t]) and np.array_equal(s['wrist_image'],wrist[t])
    assert np.allclose(s['state'],states[t],atol=1e-6),(ep,t)
    assert np.allclose(s['actions'][0],raw['actions'][t],atol=1e-6)
    framechecks+=1
    c=int(raw['count'][t]);g=gt[t]
    phase=2 if 'return' in g['grounded_subgoal'] else 0 if g['phase']=='reach' and c==0 else 1 if g['phase']=='reach' and c==1 else 3
    groups[phase].append({'episode':ep,'t':t,'phase':phase})
   if meta['pair_valid']:
    for current in meta['boundary_steps']:
     for t in meta['boundary_steps']:groups[4].append({'episode':ep,'t':t,'common_t':current,'phase':4})
   ranges[ep]={'stationary_frames':int(static.sum()),'frames':n}
 # Equal weight for start/continue/stop/manipulation/pair; same source rows in both arms.
 rng=np.random.default_rng(42);width=max(map(len,groups));rows=[]
 for phase,group in enumerate(groups):
  order=rng.permutation(len(group))
  for i in range(width):rows.append({**group[int(order[i%len(group)])],'variant':int(i%4)})
 rows=[rows[i] for i in rng.permutation(len(rows))]
 dump(RUN/'sample_manifest.json',rows)
 dump(RUN/'sampling_audit.json',{'original_group_sizes':list(map(len,groups)),'weighted_rows':len(rows),'verified_original_frames':framechecks,'static_definition':'current/previous image MAE<0.5/255 in both cameras and state max difference<0.002; no GT','episode_static':ranges,'pair_only_episodes':[0,11,20]})
 base=json.loads((ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116/spec.json').read_text())
 for arm,experimental in [('control',False),('count_aux',True)]:
  dataset=RUN/f'dataset_{arm}';dump(dataset/'settings.json',{'experiment':experimental,'temporal_index':'order' if experimental else 'absolute'})
  base.update(arm=arm,dataset=str(dataset),init_checkpoint=str(ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'),checkpoint_base_dir=str(RUN/'ckpt'),temporal_index='order' if experimental else 'absolute',count_loss_weight=.05 if experimental else 0.)
  base['train'].update(steps=400,save_interval=100,peak_lr=5e-5,decay_lr=5e-6)
  base['notes']='Matched 3 layouts x clean/DART; existing data only; frozen normalization and native control. Package comparison, not isolated auxiliary-loss ablation.'
  dump(RUN/f'{arm}.json',base)
 protocol={'budget':{'arms':['control','count_aux'],'optimizer_updates_each':400,'devices':'4 A100','global_batch':64,'seed':42},'split':audit['splits'],
  'pair_exclusion':audit['accepted_pairs_by_split'],'normalization':'identical to current absolute-joint checkpoint; no recomputation',
  'checkpoints':'retain official step indices 100,200,300,399; choose on validation only, report all',
  'gates':{'heldout_balanced_count_accuracy':.95,'bidirectional_paired_action_accuracy':.90,'time_variant_decision_agreement':.90,'time_variant_count_accuracy':.95,'native_action_mae_relative_to_control_max_ratio':1.10},
  'action_gate_definition':'At verified matched boundaries, first16 raw joint-target max distance to native rest: stop<=0.05rad, continue>=0.10rad; ambiguous fails. Also retain first4 used targets and 20-step expert MAE.',
  'count_eval':'balanced critical checkpoints at count0/1/2; native and stationary-repeat histories; heldout validation214, test221/232; invalid pair221 excluded from pair accuracy only',
  'validation_selection':'highest minimum(normal/time-augmented count accuracy, paired action accuracy); tie lowest native action MAE; no test selection',
  'closed_loop':'only if all offline gates pass on validation and final test; three models x 6 policy seeds x normal/history-delay =36 main-layout trials; no physical pauses; native end rules',
  'fixed_execution':{'joint_action':'absolute','chunk':4,'joint_alpha':.5,'noise':'per_episode','denoise_steps':10,'load_dtype':'native_bfloat16'},
  'forbidden':'no new scene, end-rule, forced-stop, GT policy inputs, large collection, or automatic extra training beyond 400 steps per arm'}
 dump(RUN/'protocol.json',protocol)
 print(json.dumps({'weighted_rows':len(rows),'groups':list(map(len,groups)),'verified_frames':framechecks,'protocol_sha256':hashlib.sha256((RUN/'protocol.json').read_bytes()).hexdigest()}),flush=True)
if __name__=='__main__':main()

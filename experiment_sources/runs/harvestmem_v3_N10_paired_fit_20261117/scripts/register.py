"""Register train-only fitting and conditional holdout evaluation before updates."""
import time
from common import *

assert not (RUN/'protocol.json').exists()
for d in ['scripts','logs','checkpoints','teachers','cache','results']:
    (RUN/d).mkdir(parents=True,exist_ok=True)
events=json.loads((PREVIOUS/'events.json').read_text())
eligible=[r for r in events if r['N']==10 and r['k'] in (9,10)]
layouts=sorted({r['layout_sha256'] for r in eligible if r['split']=='train'})[:2]
train=[r for r in eligible if r['split']=='train' and r['layout_sha256'] in layouts]
holdout=[r for r in eligible if r['split']=='holdout']
assert len(train)==8 and len(holdout)==12
assert not set(layouts)&{r['layout_sha256'] for r in holdout}
assert all(r['episode']<200 and r['episode']!=232 for r in train+holdout)
stages=[dict(name='paired400',steps=400,peak_lr=5e-5,position='adarms'),
        dict(name='long1600',steps=1600,peak_lr=5e-5,position='adarms'),
        dict(name='lr400',steps=400,peak_lr=5e-4,position='adarms'),
        dict(name='token400',steps=400,peak_lr=5e-4,position='action_tokens')]
spec=dict(created_unix=time.time(),authorization='N10 paired small-sample fit; train pass then holdout; otherwise training-strength then injection-position diagnosis',
    seed=42,base_checkpoint=str(CHECKPOINT),train=train,holdout=holdout,
    selection='first two train layout hashes; both clean/DART and physical k9/10; holdout original three N10 layouts',
    teacher={'continue':'canonical_v31 shared geometry next-target pregrasp planner, first20 guarded commands',
             'stop':'existing rest-joint interpolation max0.01rad per command, open gripper, first20 guarded commands',
             'k9':'continue','k10':'stop','same_anchor_exact':True,
             'physical_k_and_N_unchanged':True,'all_teacher_first16_semantics_must_pass':True},
    trainable='69024 count_condition parameters only; frozen K0; reset same initial weights for every stage',
    batch=16,devices=4,pair_noise='original flow sampling; fixed common noise for semantic evaluation',
    loss='unchanged original flow matching loss on paired expert action targets,20x32',
    stages=stages,stage_rule='evaluate final checkpoint on train at seeds7,37; stop at first train pass then holdout once; no holdout tuning',
    optimizer={'name':'AdamW','warmup_steps':20,'end_lr_fraction':0.1,'b1':.9,'b2':.95,'eps':1e-8,'weight_decay':1e-10,'clip_gradient_norm':1.},
    train_pass={'boundary_correct_min':.9,'continue_recall_min':.9,'stop_recall_min':.9,'uncertain_rate_max':.1,'each_noise_seed_must_pass':True},
    seeds=[7,37],decision_spec=json.loads((PREVIOUS/'protocol.json').read_text())['release_spec']['decision_spec'],
    input_contract={'N':10,'k':[9,10],'history_frames':32,'absolute_time':True,'predict':20,'execute':16,'state_input':False},
    limitations=['only two train layouts; descriptive fit diagnosis, not general benchmark',
                 'holdout layouts previously seen by K0 and previous L1 evaluation; branch-training holdout only',
                 'no full closed-loop and no backbone unfreezing','no k11 stop-side test','no reserved232/1197 trajectories'],
    core_changes=False,occupier_pid=1501965)
write_json(RUN/'protocol.json',spec)
protected=json.loads((PREVIOUS/'protected.json').read_text())
for p in protected:assert sha(p['path'])==p['sha256']
write_json(RUN/'protected.json',protected)
write_json(RUN/'checkpoint_stats_before.json',[{'path':str(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in CHECKPOINT.rglob('*') if p.is_file()])
print(json.dumps({'protocol_sha256':sha(RUN/'protocol.json'),'train_ids':[r['id'] for r in train],'holdout_ids':[r['id'] for r in holdout]}),flush=True)

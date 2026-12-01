import time,dataclasses
from common import *
from memory_management.count_decision import DecisionSpec

assert not (RUN/'protocol.json').exists()
old=json.loads((FROZEN/'protocol.json').read_text())
adapter=FROZEN/'checkpoints/weighted400_step0400.npz'
assert sha(adapter)=='356d6bc0651ad8c161c451d2dacb6e08acd3c2b28983b0d44ba25097666e9e83'
spec=dict(created=time.time(),authorization='Test whether full return plus40static frames training coverage solves closedloop stopping, no relaxed thresholds',
    train=old['train'],holdout=old['holdout'],seed=42,seeds=[7,37],expanded_seeds=[7,37,101,202,303,404],
    initial_checkpoint=str(adapter),initial_sha256=sha(adapter),base_hash='4ce4e8a80df1897d8257e510a03d3d4b9dad9237e3b5091c46728695d4ccf20c',
    arms=['short_control','full_coverage'],stages=[dict(total=400,updates=400),dict(total=1600,updates=1200)],
    stage_rule='Both arms independently warmstart same original adapter. At400 evaluate full train. If fullcoverage train gate fails, extend BOTH matched arms to1600. Never tune on holdout.',
    train_gate='each seed7/37: all8paired first16 correct AND all8 k10 native stable stop AND all4 physicalk9 continue completes nextpick; then expanded6seed train all24pairs; holdout only if all pass',
    batch=16,devices=4,peak_lr=1e-4,warmup=20,end_lr_fraction=.1,
    loss=old['loss'],loss_tail='mask unexecuted postterminal target slots; normalize each example over actual action weights',
    sampling='8 original continue anchor examples per update;8 stop examples,one per anchor. Short repeats original20steps. Full cycles query offsets0,16,32,... strictly before native finish. Equal class and anchor mass.',
    expert='same original guarded max.01rad/step rest interpolation,then hold until native40; record real images/states through termination, no stepping after termination; final20 target padding is masked',
    architecture='same69024 count_condition parameters, same adaRMS injection; frozen K0',
    history='original causal32frames and absolute time; original encoder with all live expert frames; no future cached episode features beyond anchor',
    decision_spec=dataclasses.asdict(DecisionSpec()),native_stop=dict(hold=40,joint=.05,velocity=.05,finger=.03),
    native_budget=2800,predict=20,execute=16,denoising_steps=10,
    evaluation='same real observation feedback and refreshed query noise; no terminal hold or expert action substitution',
    limits=['branch holdout seen by K0 and earlier evaluations','physical9/input10 stop behavior separate from environment task success','no reserved232/1197','no whole episode from start or mixedN'],
    occupier_pid=1501965)
assert spec['decision_spec']==old['decision_spec']
for name in ['logs','results','teachers','samples','checkpoints','scripts','evals']:(RUN/name).mkdir(parents=True,exist_ok=True)
write_json(RUN/'protocol.json',spec)
protected=json.loads((CLOSED/'protected.json').read_text())
for row in spec['train']:
    p=FROZEN/'teachers'/f"event_{row['id']:04d}.json"
    protected.append(dict(path=str(p),sha256=sha(p)))
assert all(sha(x['path'])==x['sha256'] for x in protected)
write_json(RUN/'protected.json',protected)
write_json(RUN/'checkpoint_stats_before.json',[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in CHECKPOINT.rglob('*') if p.is_file()])
print('REGISTERED',sha(RUN/'protocol.json'),flush=True)

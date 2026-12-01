"""Freeze the budget and all evaluation selections before model updates."""
import json
import subprocess
import time
from common import *

assert not (RUN / 'protocol.json').exists(), 'Do not overwrite a registered experiment'
RUN.mkdir(exist_ok=True)
for name in ['scripts', 'logs', 'checkpoints', 'cache', 'attempts']:
    (RUN / name).mkdir(exist_ok=True)
rows = event_rows()
layouts = json.loads((M0 / 'layout_split.json').read_text())['rows']
closed = []
for n in range(2, 11):
    eligible = [r for r in layouts if r['split'] == 'holdout' and r['purpose'] == 'train_clean' and r['N'] == n]
    row = min(eligible, key=lambda r: r['layout_sha256'])
    closed.append({k: row[k] for k in ['global_episode', 'N', 'actual_layout_seed', 'layout_sha256']})
intervention_ids = [r['id'] for r in rows if r['split'] == 'holdout' and r['k'] >= r['N'] - 1]
spec = dict(created_unix=time.time(), authorization='User authorized mixed-N L1, single-N=10 diagnosis, then paired closed-loop under the registered gates.',
    base_checkpoint=str(CHECKPOINT), arms=['mixed_N', 'single_N10'], seed=42,
    steps_per_arm=400, global_batch=16, devices=4, per_device_batch=4,
    sampling={'stop': .5, 'continue': .5, 'within_class': 'uniform event with replacement'},
    optimizer={'name': 'AdamW', 'b1': .9, 'b2': .95, 'eps': 1e-8, 'weight_decay': 1e-10,
               'clip_gradient_norm': 1., 'warmup_steps': 20, 'peak_lr': 5e-5, 'end_lr': 5e-6,
               'source': 'same short-run schedule as prior 400-update experiment; fixed before training; no search'},
    loss='unchanged original K0 flow loss; decision-trigger samples only; no counterfactual action relabeling',
    trainable='count_condition only, 69024 parameters; all K0 frozen; no EMA',
    checkpoint_rule='save 0/100/200/300/400; evaluate final step400 only; no holdout checkpoint selection',
    input_contract={'frames':32, 'temporal':'absolute', 'action':'delta_joint', 'noise':'per_query', 'predict':20, 'execute_max':16, 'discrete_state_input':False},
    release_spec=json.loads((ENGINEERING / 'frozen_engineering_spec.json').read_text()),
    offline={'natural_all_holdout_events': True, 'single_N10_scope':'N10 holdout only',
        'policy_noise_seed':7, 'intervention_event_ids':intervention_ids,
        'interventions':['fixed N: k=N-1 versus N', 'continue side: k=N-2 versus N-1',
                         'stop side: k=N versus N+1 when N<10', 'fixed k=2: prompt N=2 versus N=3 (mixed-N arm)'],
        'N10_stop_same_side_limitation':'Count embedding supports 0..10; no second stop-side value exists for N10. Report as unavailable, never fabricate k=11 or clip it.',
        'decision_measurement':'execute at most 16 predicted commands from matched restored expert anchors; original guard and environment termination remain active; report actual executed length',
        'boundary_flip':'both k=N-1 continue and k=N stop on the same anchor/noise',
        'same_side_stability':'both members produce the correct same-side label; report continue and stop sides separately with unavailable strata',
        'thresholds':{'stop_recall_min':.9,'continue_recall_min':.9,'uncertain_rate_max':.1,'boundary_flip_min':.8,'same_side_stability_min':.9},
        'report_strata':['N','k','clean/DART','layout'], 'holdout_retuning':False},
    paired_closed_loop={'mixed_pass_required':True,'layouts':closed,'policy_seeds':[7,37],
        'arms':['K0_same_new_protocol','mixed_N_L1_oracle_k'], 'single_N10':'if single-N passes, add its N10 comparisons; diagnostic only',
        'max_steps':2800,'planner':'existing shared geometry; initial startup common; later only after model motion indicates continue',
        'metrics':['local grasp and release','start failure','early stop','overpick','native stop success','guard interventions'],
        'no_retries_for_policy_failures':True},
    no_automatic_L2_L3=True, reserved_232_1197='do not open trajectories, images, actions or predictions',
    occupier='keep running throughout', changes='new run scripts/artifacts only; original source, scene, endings, datasets and K0 checkpoint unchanged')
protected=[]
for item in json.loads((ENGINEERING / 'implementation_manifest.json').read_text()):
    assert sha(item['path']) == item['after_sha256'], item['path']
    protected.append({'path':item['path'],'sha256':sha(item['path'])})
for p in [ROOT/'fruit_picking/task_v2_env.py',ROOT/'fruit_picking/task_v2_spec.py',M0/'layout_split.json',ENGINEERING/'frozen_engineering_spec.json',DATA/'meta/episodes.json']:
    protected.append({'path':str(p),'sha256':sha(p)})
write_json(RUN/'protocol.json',spec)
write_json(RUN/'events.json',rows)
write_json(RUN/'protected.json',protected)
write_json(RUN/'checkpoint_stats_before.json',[{'path':str(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in CHECKPOINT.rglob('*') if p.is_file()])
print(json.dumps({'run':str(RUN),'protocol_sha256':sha(RUN/'protocol.json'),'events':len(rows),'closed_layouts':closed},ensure_ascii=False),flush=True)

from common import *
p=json.loads((SOURCE/'protocol.json').read_text());initial=SOURCE/'checkpoints/control_400.npz'
assert sha(initial)=='78eb7c760d8bc2f20892ac00f1a7ca8287a48f26b8a32a4fab7e597d26bd7888'
spec={k:p[k] for k in ('train','base_hash','decision_spec','rest','seeds','stages','peak_lr','batch','seed')}
spec.update(initial_checkpoint=str(initial),initial_sha256=sha(initial),arms=['control','coverage'],expanded_seeds=[101,211],
    gate='Each arm must pass all8 train anchors for seeds7/37 before expanded noise or fresh holdout. Expanded scores are reported as observed, without extra training to reach100%. Native40 and all prior predicates unchanged.',
    fresh_holdout=dict(candidate_seed_start=6100000,layouts=3,selection='First3 generator layouts with N10 and geometry absent from all existing200 training layouts; chosen without model outcomes. Only generate/run after train gate. No1239,232,1197 or reserved final-val seeds.',noise_seeds=[7,37]),
    treatment='Each400 updates, same initial, optimizer, seed42,8continue8stop. Only907 stop differs:200full (50initial labels replaced by slowJ1),75oldhold,75oldgentle,50new recovery. Preserve exact75 oldJ4+/J6- edge exposures and positive coverage of every prior edge window. All917/918/k9 and other anchors keep identical indices per update.',
    teacher='Actual train907 archived query states only. Gentle max0.001rad target increment per step to rest; slow initial J1<=0.001rad target increment and observed abs velocity<=0.05rad/s, other joints original0.01 interpolation. Native40; keep positive incoming hold uninterrupted.',
    diagnostic_exclusions=[1239],cases=[])
cases=[(SOURCE,'control',7,0,'slow_j1'),(PREV_L2,'l2',7,48,'gentle'),(PREV_L2,'l2',7,80,'gentle'),(PREV_L2,'l2',7,96,'gentle'),(PREV_L2,'l2',7,128,'gentle'),(EDGE,'edge',37,256,'gentle'),(EDGE,'edge',37,272,'gentle')]
for root,arm,seed,offset,kind in cases:
    folder=root/'evals'/f'{arm}_400_train_gate';summary=json.loads((folder/'summary.json').read_text())
    pair=next(x for x in summary['pairs'] if x['k10']['event_id']==907 and x['k10']['noise_seed']==seed)
    case=folder/'cases'/f"pair_{pair['pair_id']:03d}_k10"
    spec['cases'].append(dict(event=907,seed=seed,offset=offset,kind=kind,source=str(case),source_sha256=sha(case/'steps.jsonl')))
assert not (RUN/'protocol.json').exists()
for sub in ('logs','results','checkpoints','samples','teachers','evals','fresh'):(RUN/sub).mkdir()
write_json(RUN/'protocol.json',spec)
protected=json.loads((SOURCE/'protected.json').read_text())
for path in [SOURCE/'checkpoints/control_400.npz',SOURCE/'checkpoints/rebalanced_400.npz',SOURCE/'samples/bank.pkl',SOURCE/'protocol.json']:
    protected.append(dict(path=str(path),sha256=sha(path)))
write_json(RUN/'protected.json',protected)
print('REGISTERED',spec['initial_sha256'],flush=True)

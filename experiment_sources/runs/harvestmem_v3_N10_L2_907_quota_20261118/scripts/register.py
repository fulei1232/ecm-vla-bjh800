from common import *
p=json.loads((SOURCE/'protocol.json').read_text());initial=SOURCE/'checkpoints/edge_400.npz'
assert sha(initial)=='8535a288bb7752db40d6a81d13a61c0d71dea6de69e0d37b2c2cadffb403f9e5'
spec={k:p[k] for k in ('train','holdout','base_hash','decision_spec','rest','seeds','stages','peak_lr','batch','seed','gate')}
spec.update(initial_checkpoint=str(initial),initial_sha256=sha(initial),arms=['control','rebalanced'],
    treatment='Both start at current edge400. Each400 extra updates, batch16,8 continue8 stop. Control repeats previous edge-arm exact sequence. Only907 treatment stop slots change:200 original (offset0/16/32/48 =100/50/25/25),100 old recovery,50 new hold,50 new gentle. Each new mode has25 seed7 and25 seed37 exposures. Other anchors and k9 sequence identical.',
    teacher='Hold eligible measured seven joints; gentle interpolation to rest max0.001rad target increment per control step. Native40 required, preserve any positive incoming streak. All new observations use original L1 input and causal history at real16-step query boundaries.',cases=[])
for seed,offset,hold in [(7,16,False),(7,32,False),(7,80,True),(37,16,True),(37,32,True),(37,48,False)]:
    spec['cases'].append(dict(event=907,seed=seed,offset=offset,modes=['hold','gentle'] if hold else ['gentle']))
assert not (RUN/'protocol.json').exists()
for sub in ('logs','results','checkpoints','samples','teachers','evals'):(RUN/sub).mkdir()
write_json(RUN/'protocol.json',spec)
protected=json.loads((SOURCE/'protected.json').read_text())
for path in [SOURCE/'checkpoints/control_400.npz',initial,SOURCE/'samples/bank.pkl',SOURCE/'protocol.json']:
    protected.append(dict(path=str(path),sha256=sha(path)))
write_json(RUN/'protected.json',protected)
print('REGISTERED',spec['initial_sha256'],flush=True)

"""Freeze diagnostic contrasts; no variant is a replacement acceptance score."""
import time
from common import *
old=json.loads((CLOSED/'protocol.json').read_text())
assert not (RUN/'protocol.json').exists()
ids=[387,397,907,1205];seeds=[7,37,303]
rows=[next(r for r in old['rows'] if r['id']==i) for i in ids]
pairs=[dict(pair_id=i,row=r,noise_seed=s) for i,(s,r) in enumerate((s,r) for s in seeds for r in rows)]
spec={**old,'created_unix':time.time(),'authorization':'User asks further causal diagnosis of paired closed-loop failures, unchanged thresholds',
    'rows':rows,'seeds':seeds,'pairs':pairs,'pairs_total':12,'arms_total':48,'arms':[10],
    'modes':['refresh','fixed_noise','terminal_hold','expert_stop'],
    'selection':'diagnostic subset: clean387/DART907 matched layout, training success397, holdout success1205; seeds7,37,303 cover both original successes',
    'mode_definitions':dict(refresh='exact prior per-query baseline',fixed_noise='same initial latent reused at every query; actual observation/history feedback unchanged',
        terminal_hold='same model first16 commands, then hold its last guarded absolute target; diagnostic controller only, not a model success',
        expert_stop='same original expert max0.01rad return-to-rest interpolation then hold; environment/execution positive control only'),
    'probe_queries':[0,1,2,4],'probe_seeds':[7,37,101,202,303,404],
    'probes':'fixed identical current observation/history: compare fixed and refreshed latent ensembles; never execute these extra predictions',
    'original_acceptance_unchanged':dict(pairs=60,strict_success=2,stop_success=2,continue_success=60),
    'native_stop_success':'same original finish_signal /40step conditions at physical9; preserve native N10 task failure separately',
    'workers':4,'diagnostic_only':True,'not_acceptance':True,'no_optimization':True,
    'cached_analysis_sha256':sha(RUN/'cached_analysis.json')}
assert sha(spec['adapter'])==spec['adapter_sha256']
for name in ('logs','cases','results','probes','scripts'):(RUN/name).mkdir(parents=True,exist_ok=True)
write_json(RUN/'protocol.json',spec)
protected=json.loads((CLOSED/'protected.json').read_text())
protected += [dict(path=str(p),sha256=sha(p)) for p in (CLOSED/'scripts').glob('*.py')]
protected += [dict(path=str(p),sha256=sha(p)) for p in (CLOSED/'cases').glob('*_k10/*.json*')]
assert all(sha(x['path'])==x['sha256'] for x in protected)
write_json(RUN/'protected.json',protected)
write_json(RUN/'checkpoint_stats_before.json',[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in CHECKPOINT.rglob('*') if p.is_file()])
print('REGISTERED',len(pairs),'cases x4 modes; SHA',sha(RUN/'protocol.json'))

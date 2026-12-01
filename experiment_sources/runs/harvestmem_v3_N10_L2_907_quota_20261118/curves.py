from pathlib import Path
import json,sys
r=Path(sys.argv[1]);s=json.loads((r/'protocol.json').read_text());out={}
for arm in ('initial','control','rebalanced'):
    f=r.parent/'harvestmem_v3_N10_L2_edge_train_20261118/evals/edge_400_train_gate' if arm=='initial' else r/'evals'/f'{arm}_400_train_gate'
    for p in (f/'cases').glob('*_k10/result.json'):
        c=json.loads(p.read_text())
        if c['event_id'] not in (907,917,918):continue
        rows=[json.loads(l) for l in (p.parent/'steps.jsonl').open()]
        out[f"{arm}_{c['event_id']}_{c['noise_seed']}"]={'hold':[x['finish_streak'] for x in rows],
            'position':[max(abs(v-t) for v,t in zip(x['q'],s['rest'])) for x in rows]}
print(json.dumps(out))

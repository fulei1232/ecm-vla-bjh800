import argparse
from collections import Counter
from common import *
p=argparse.ArgumentParser();p.add_argument('--variant',required=True);args=p.parse_args()
meta=json.loads((RUN/'results'/f'{args.variant}_predictions.json').read_text())
cases=[]
for path in (RUN/'results').glob(f'{args.variant}_execution_*.jsonl'):
    cases.extend(json.loads(l) for l in path.read_text().splitlines())
assert len(cases)==len(meta['requests']) and len({c['request_id'] for c in cases})==len(cases)
assert all(len(c['steps'])==16 for c in cases)
spec=json.loads((RUN/'protocol.json').read_text());per_seed={};allpairs=[]
for seed in spec['seeds']:
    subset=[c for c in cases if c['noise_seed']==seed];index={(c['event_id'],c['input_k']):c for c in subset}
    pairs=[]
    for eid in sorted({c['event_id'] for c in subset}):
        a,b=index[eid,9],index[eid,10]
        assert a['anchor']==b['anchor']
        pair=dict(event_id=eid,physical_k=a['physical_k'],noise_seed=seed,k9=a['signal'],k10=b['signal'],
                  correct=a['signal']=='continue' and b['signal']=='stop',away9=a['away_m'],away10=b['away_m'])
        pairs.append(pair);allpairs.append(pair)
    def rate(k):
        rows=[c for c in subset if c['input_k']==k]
        return sum(c['signal']==c['expected'] for c in rows)/len(rows)
    boundary=sum(p['correct'] for p in pairs)/len(pairs)
    uncertain=sum(c['signal']=='uncertain' for c in subset)/len(subset)
    gates=dict(boundary=boundary>=.9,continue_recall=rate(9)>=.9,stop_recall=rate(10)>=.9,uncertain=uncertain<=.1)
    per_seed[str(seed)]=dict(boundary_correct=sum(p['correct'] for p in pairs),pairs=len(pairs),boundary_rate=boundary,
        continue_recall=rate(9),stop_recall=rate(10),uncertain_rate=uncertain,passed=all(gates.values()),gates=gates,
        transitions={str(k):v for k,v in Counter((p['k9'],p['k10']) for p in pairs).items()})
result=dict(variant=args.variant,passed=all(x['passed'] for x in per_seed.values()),per_seed=per_seed,pairs=allpairs,
    windows=len(cases),paired_anchors_exact=True,MAE8=meta['MAE8'],protocol_sha256=sha(RUN/'protocol.json'))
write_json(RUN/'results'/f'{args.variant}_metrics.json',result)
if args.variant.endswith('_train') and args.variant!='zero_train' and result['passed']:
    assert not (RUN/'train_pass.json').exists()
    write_json(RUN/'train_pass.json',dict(passed=True,stage=args.variant.removesuffix('_train'),metrics=result))
print(json.dumps(result),flush=True)

"""Summarize per-N boundary results; same-side behavior is measured in full episodes."""
from common import *
rows=json.loads((RUN/'evals/scale_fresh/summary.json').read_text())['pairs']
out=[]
for n in range(2,11):
    selected=[p for p in rows if p['stop_result']['N']==n]
    out.append(dict(N=n,pairs=len(selected),strict=sum(p['strict_success'] for p in selected),
        continue_first=sum(p['continue_result']['first_signal']=='continue' for p in selected),stop_first=sum(p['stop_result']['first_signal']=='stop' for p in selected)))
write_json(RUN/'results/decision_by_N.json',dict(boundary=out,same_side='Measured from first release decisions across intermediate k in the subsequent native full-task runs; no additional perturbation trials.'))
print('DECISION_BY_N',out,flush=True)

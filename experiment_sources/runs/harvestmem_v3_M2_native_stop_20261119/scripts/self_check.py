"""Small checks of the changed sampler and collection-point selection."""
import numpy as np
from sampling import Sampler,OriginalSampler

records=[]
for label in ('continue','stop'):
    records.append(dict(kind='legacy',label=label,N=10,weight=1))
for kind in ('paired_continue','native_continue','full_stop','recovery'):
    for n in range(2,11):
        records.append(dict(kind=kind,label='continue' if 'continue' in kind else 'stop',N=n,layout=str(n)))
old_count=len(records)
for n in range(2,10):
    for offset in (0,16):records.append(dict(kind='model_stop',label='stop',N=n,layout=str(n),offset=offset))
original=OriginalSampler(records[:old_count]);control=Sampler(records,arm='control');coverage=Sampler(records,arm='coverage')
for step in range(2000):
    a,k=original.batch(step);b,l=control.batch(step);c,m=coverage.batch(step)
    assert a==b and k==l==m and a[:8]==c[:8]
    assert sum(records[i]['label']=='continue' for i in c)==8
    assert [records[i]['N'] for i in a]==[records[i]['N'] for i in c]
    for slot in (11,12,13,14):
        assert (c[slot]>=old_count)==(records[a[slot]]['N']<10)
print('SAMPLER_CHECK_OK: 2000 updates; continue/count/N exact; absent-N fallback explicit',flush=True)

import recover_native
recover_native.spec={'rest':[0.]*7}
trace=[dict(q=[.06]*7) for _ in range(300)]
result=dict(target_t=100,queries=[dict(t=t,decision_active=True,count_k=4) for t in (100,116,132,164,228)])
points=recover_native.select_points(result,trace,4)
assert len(points)==4 and points[0]==(100,'first_target') and (228,'offset_128') in points
assert recover_native.select_points(dict(target_t=None),trace,4)==[]
assert recover_native.select_points(dict(target_t=100,queries=[]),trace,4)==[]
print('POINT_SELECTION_CHECK_OK: first/offset/edge; no target has no manufactured teacher',flush=True)

"""Preflight exact schedule and post-training actual exposure checks."""
from common import *
from sampling import indices_for
import pickle,numpy as np,jax
def audit_bank():
    spec=json.loads((RUN/'protocol.json').read_text());path=RUN/'samples/bank.pkl';bank=pickle.loads(path.read_bytes())
    assert sha(path)==json.loads((RUN/'samples/audit.json').read_text())['sha256']
    source=pickle.loads((SOURCE/'samples/bank.pkl').read_bytes());assert bank['records'][:len(source['records'])]==source['records']
    for a,b in zip(bank['samples'],source['samples']):
        assert jax.tree.structure(a)==jax.tree.structure(b)
        assert all(np.array_equal(x,y) for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)))
    orders={arm:np.array([indices_for(bank,arm,i) for i in range(400)],dtype='<i4') for arm in spec['arms']}
    records=bank['records'];slot=8+[records[ids[0]]['event'] for ids in bank['full']].index(907)
    mask=np.arange(16)!=slot;assert np.array_equal(orders['control'][:,mask],orders['rebalanced'][:,mask])
    old=json.loads((SOURCE/'results/edge_400_training.json').read_text())
    assert hashlib.sha256(orders['control'].tobytes()).hexdigest()==old['order_sha256']
    results={}
    for arm,order in orders.items():
        counts=np.bincount(order.ravel(),minlength=len(records));assert counts.sum()==6400
        for row in spec['train']:
            for k in (9,10):assert sum(n for n,r in zip(counts,records) if r['event']==row['id'] and r['k']==k)==400
        groups={}
        for n,r in zip(counts,records):
            if r['event']!=907 or r['k']!=10:continue
            key=r.get('source','original');groups[key]=groups.get(key,0)+int(n)
        if arm=='rebalanced':
            for key,n in [('original',200),('actual_deviation',100),('current_hold',50),('current_gentle',50)]:assert groups[key]==n
            assert groups.get('edge_hold',0)==groups.get('edge_gentle',0)==0
            for seed in (7,37):
                for kind in ('hold','gentle'):assert sum(n for n,r in zip(counts,records) if r.get('source')=='current_'+kind and r['rollout_seed']==seed)==25
            for offset,n in [(0,100),(16,50),(32,25),(48,25)]:assert sum(v for v,r in zip(counts,records) if r['event']==907 and r['k']==10 and not r.get('source') and r['offset']==offset)==n
        else:assert groups['original']==200 and groups['edge_hold']==100 and groups['edge_gentle']==100
        results[arm]=dict(order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),exposures=counts.tolist(),groups907=groups)
    assert np.array_equal(orders['control'][0],orders['rebalanced'][0])
    h=hashlib.sha256()
    for index in orders['control'][0]:
        for key,value in jax.tree_util.tree_flatten_with_path(bank['samples'][index])[0]:
            a=np.asarray(value);assert a.dtype.kind!='O';h.update(str(key).encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    result=dict(arms=results,first_indices=orders['control'][0].tolist(),first_values_sha256=h.hexdigest(),samples_sha256=sha(path),
        initial_sha256=spec['initial_sha256'],seed=42,first_noise_fold_in=0,other_anchor_sequences_identical=True,source_samples_unchanged=True,control_sequence_exact=True)
    write_json(RUN/'sampling_audit.json',result);print('SAMPLING_AUDIT',{a:v['groups907'] for a,v in results.items()},flush=True)
    return result
if __name__=='__main__':audit_bank()

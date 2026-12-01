"""One training-only schema check before combining cached and new supervision."""
from common import *
import copy,pickle
import numpy as np
import jax
from openpi import transforms
os.chdir(VENDOR)
spec=json.loads((RUN/'protocol.json').read_text());_,dc,ds,output=data_contract()
transform=transforms.compose([*dc.repack_transforms.inputs,*dc.data_transforms.inputs,transforms.Normalize(dc.norm_stats,use_quantiles=dc.use_quantile_norm),*dc.model_transforms.inputs])
old=pickle.loads((BASELINE/'samples/bank.pkl').read_bytes())['samples'][0]
checked=[]
for n in spec['Ns']:
    row=next(r for r in spec['native_continue'] if r['N']==n)
    raw=copy.deepcopy(ds[row['sample_index']]);expected=np.asarray(raw['actions']).copy()
    raw.update(count_k=np.int32(row['k']),decision_active=np.bool_(True));sample=transform(raw)
    assert jax.tree.structure(old)==jax.tree.structure(sample)
    assert [np.shape(x) for x in jax.tree.leaves(old)]==[np.shape(x) for x in jax.tree.leaves(sample)]
    actual=output(dict(state=np.asarray(sample['state']).copy(),actions=np.asarray(sample['actions']).copy()))['actions']
    error=float(abs(actual-expected).max());assert error<1e-5
    checked.append(dict(N=n,event=row['id'],roundtrip_max=error))
write_json(RUN/'input_preflight.json',dict(training_only=True,checked=checked,compatible_with_legacy_bank=True,no_training_or_policy_rollout=True))
print('INPUT_PREFLIGHT',checked,flush=True)

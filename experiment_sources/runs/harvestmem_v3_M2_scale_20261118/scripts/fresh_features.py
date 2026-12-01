from common import *
import jax,jax.numpy as jnp,numpy as np
from openpi.models import model as model_lib
from mme_vla_suite.policies.policy import MME_VLA_Policy
cfg,dc,ds,decode=data_contract();model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16));model.eval()
assert base_hash(model)['sha256']==json.loads((RUN/'protocol.json').read_text())['base_hash']
policy=MME_VLA_Policy(model,norm_stats=dc.norm_stats,use_quantiles=dc.use_quantile_norm)
rows=[];coverage=[]
for folder in sorted((RUN/'fresh').glob('layout_*')):
    meta=json.loads((folder/'capture.json').read_text());coverage.append(dict(layout=folder.name,complete=meta['complete'],anchors=list(meta['anchors']),expert_success=meta['expert_success'],expert_outcome=meta['expert_outcome']))
    if not meta['rows']:continue
    frames=np.load(folder/'prefix.npz');assert sha(folder/'prefix.npz')==meta['prefix_sha256'];dest=folder/'features';dest.mkdir()
    buf=policy.mem_buffer
    for start in range(0,len(frames['front']),16):
        ids=list(range(start,min(start+16,len(frames['front']))));images=frames['front'][ids,None];states=frames['state'][ids]
        if len(ids)<16:
            images=np.concatenate([images,np.repeat(images[-1:],16-len(ids),0)]);states=np.concatenate([states,np.repeat(states[-1:],16-len(ids),0)])
        buf.add_buffer(images,states,ids)
        for t in ids:np.save(dest/f'token_emb_{t}.npy',buf._history_feats[t],allow_pickle=True)
        buf._history_feats.clear()
    rows.extend(meta['rows']);print('FRESH_FEATURES',folder.name,len(frames['front']),flush=True)
write_json(RUN/'fresh/rows.json',dict(rows=rows,coverage=coverage,source='Fresh expert prefixes; no model results used for selection; incomplete layouts retained in coverage.'))

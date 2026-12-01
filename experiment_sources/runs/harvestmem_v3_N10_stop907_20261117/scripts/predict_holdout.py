"""Read branch-holdout examples only after the registered train gate passes."""
from model_io import *
import jax.numpy as jnp
from openpi.models import model as model_lib
from memory_management.count_condition import install_count_condition

gate=json.loads((RUN/'train_pass.json').read_text());assert gate['passed']
spec=json.loads((RUN/'protocol.json').read_text());arm=next(s for s in spec['stages'] if s['name']==gate['stage'])
cfg,output,rows,samples=samples_for('holdout')
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16));model.eval()
before=base_hash(model);install_count_condition(model,seed=spec['seed'])
if arm['position']=='action_tokens':inject_at_tokens(model)
load_adapter(model,RUN/'checkpoints'/f"{arm['name']}_step{arm['steps']:04d}.npz")
mae=predictions(model,samples,rows,output,spec['seeds'],arm['name']+'_holdout')
assert base_hash(model)==before
print('HOLDOUT_PREDICTIONS',arm['name'],mae,flush=True)

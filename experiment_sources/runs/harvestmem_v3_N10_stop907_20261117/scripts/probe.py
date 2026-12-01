"""Frozen-weight normalization, joint error, and denoising convergence diagnostics."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.6')
from model_io import *
import jax
import jax.numpy as jnp
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from mme_vla_suite.models.integration.history_observation import HistAugObservation
from memory_management.count_condition import install_count_condition

cfg,output,rows,samples=samples_for('train')
spec=json.loads((RUN/'protocol.json').read_text());ix=2*next(i for i,r in enumerate(rows) if r['id']==907)+1
target=samples[ix]
teacher=json.loads((RUN/'teachers/event_0907.json').read_text())['pair'][1]
roundtrip=output({'state':np.asarray(target['state']).copy(),'actions':np.asarray(target['actions']).copy()})
truth=np.asarray([s['command'] for s in teacher['steps']])
roundtrip_error=float(abs(roundtrip['actions']-truth).max())
stats=json.loads((CHECKPOINT/'assets/robomme/norm_stats.json').read_text())['norm_stats']['state']
q01=np.asarray(stats['q01'][:7]);q99=np.asarray(stats['q99'][:7])
recovered_state=(np.asarray(target['state'][:7])+1)/2*(q99-q01+1e-6)+q01
state_error=float(abs(recovered_state-np.asarray(teacher['anchor']['q'][:7])).max())
assert roundtrip_error<1e-5 and state_error<1e-5
model=cfg.model.load(model_lib.restore_params(CHECKPOINT/'params',dtype=jnp.bfloat16));model.eval()
before=base_hash(model);install_count_condition(model,seed=42);load_adapter(model,Path(spec['initial_checkpoint']))
sample=nnx_utils.module_jit(model.sample_actions)
values=jax.tree.map(lambda v:jnp.repeat(jnp.asarray(v)[None],4,0),target)
obs=HistAugObservation.from_dict(values)
records=[];commands=[];normalized=[];detail=[]
for steps in [10,20,40]:
    for seed in [7,37]:
        noise=jnp.repeat(jax.random.normal(jax.random.key(seed),(1,20,32)),4,0)
        pred=np.asarray(sample(jax.random.key(seed),obs,noise=noise,num_steps=steps))[0]
        action=output({'state':np.asarray(obs.state[0]).copy(),'actions':pred.copy()})['actions']
        records.append(dict(request_id=len(records),row=rows[ix//2],input_k=10,noise_seed=seed,expected='stop',denoising_steps=steps))
        commands.append(action);normalized.append(pred)
        detail.append(dict(steps=steps,seed=seed,joint_MAE_rad=abs(action[:16,:7]-truth[:16,:7]).mean(0).tolist(),
            normalized_MAE=abs(pred[:16,:8]-np.asarray(target['actions'][:16,:8])).mean(0).tolist(),
            j5_command_first16=action[:16,4].tolist()))
assert base_hash(model)==before
np.savez(RUN/'results/convergence_predictions.npz',commands=np.stack(commands),normalized=np.stack(normalized))
write_json(RUN/'results/convergence_predictions.json',dict(requests=records,MAE8=None,diagnostic_only=True))
write_json(RUN/'diagnostics/model_probe.json',dict(roundtrip_error=roundtrip_error,state_error=state_error,detail=detail,
    targets_normalized_first16=np.asarray(target['actions'][:16,:8]).tolist(),original_K0_unchanged=True))
print('PROBE_DONE',roundtrip_error,state_error,detail,flush=True)

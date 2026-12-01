"""Gated proprioceptive input for the matched N=10 experiment."""
import inspect
import sys
import textwrap

import jax.numpy as jnp
import numpy as np
from flax import nnx

from common import RUN


class JointProjection(nnx.Module):
    def __init__(self):
        self.kernel = nnx.Param(jnp.zeros((7, 64), jnp.float32))

    def __call__(self, inputs):
        return inputs @ self.kernel.value


def physical_map(dc):
    stats = dc.norm_stats['state']
    if dc.use_quantile_norm:
        scale = (stats.q99[:7] - stats.q01[:7] + 1e-6) / 2
        center = stats.q01[:7] + scale
    else:
        scale = stats.std[:7] + 1e-6
        center = stats.mean[:7]
    return np.asarray(scale, np.float32), np.asarray(center, np.float32)


def install_feedback(model, dc, rest, enabled):
    """Zero initialization preserves both original L1 and gate-off K0."""
    scale, center = physical_map(dc)
    rest = np.asarray(rest, np.float32)
    assert scale.shape == center.shape == rest.shape == (7,)
    adapter = model.count_condition
    adapter.joint_error = JointProjection()

    def feedback_residual(module, count, active, state):
        q = state[..., :7].astype(jnp.float32) * scale + center
        error = (q - rest) / 0.05
        inputs = error if enabled else jnp.zeros_like(error)
        hidden = module.hidden(module.embedding(count)) + module.joint_error(inputs)
        residual = module.output(nnx.swish(hidden))
        return jnp.where(active[..., None], residual, jnp.zeros_like(residual))

    cls = type(model)
    source = textwrap.dedent(inspect.getsource(cls.embed_suffix))
    original = 'self.count_condition(obs.count_k, obs.decision_active)'
    assert source.count(original) == 1
    scope = dict(vars(sys.modules[cls.__module__]), feedback_residual=feedback_residual)
    code = source.replace(original, 'feedback_residual(self.count_condition, obs.count_k, obs.decision_active, obs.state)')
    exec(compile(code, str(RUN / 'scripts/feedback.py'), 'exec'), scope)
    cls.embed_suffix = scope['embed_suffix']

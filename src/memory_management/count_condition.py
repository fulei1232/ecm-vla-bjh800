"""Optional L1 adapter: frozen K0 plus a zero-output count residual."""
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.shared import nnx_utils


class CountCondition(nnx.Module):
    def __init__(self, width, seed=20261117):
        rngs = nnx.Rngs(jax.random.key(seed))
        self.embedding = nnx.Embed(11,32,rngs=rngs)
        self.hidden = nnx.Linear(32,64,rngs=rngs)
        self.output = nnx.Linear(64,width,kernel_init=nnx.initializers.zeros,
                                 bias_init=nnx.initializers.zeros,rngs=rngs)

    def __call__(self, k, active):
        residual = self.output(nnx.swish(self.hidden(self.embedding(k))))
        return jnp.where(active[...,None], residual, jnp.zeros_like(residual))


def install_count_condition(model, seed=20261117):
    if hasattr(model,'count_condition'):
        raise ValueError('count condition already installed')
    if not model.pi05:
        raise ValueError('count condition requires the audited PI0.5 K0')
    # Dedicated RNG; original model and query RNGs are not consumed or replaced.
    model.count_condition = CountCondition(model.action_in_proj.out_features,seed)
    return model


def l1_trainable_filter():
    return nnx.All(nnx.Param,nnx_utils.PathRegex(r'count_condition/.*'))


def count_data_config(data_config):
    """Explicit training opt-in: the default repacker otherwise drops new fields."""
    import dataclasses
    from openpi import transforms
    repack = data_config.repack_transforms.inputs
    if len(repack) != 1 or not isinstance(repack[0], transforms.RepackTransform):
        raise ValueError('expected audited RoboMME repack contract')
    enriched = dataclasses.replace(repack[0], structure={**repack[0].structure,
        'count_k': 'count_k', 'decision_active': 'decision_active'})
    return dataclasses.replace(data_config, repack_transforms=dataclasses.replace(
        data_config.repack_transforms, inputs=[enriched]))

"""Exact action-expert adaRMS whitelist and decision-time routing."""
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi.shared.nnx_utils import PathRegex

prefix = 'PaliGemma/llm/'
shapes = {}
for norm, layers in [('final_norm_1', ()), ('layers/pre_attention_norm_1', (18,)), ('layers/pre_ffw_norm_1', (18,))]:
    for name, tail in [('kernel', (1024, 3072)), ('bias', (3072,))]:
        shapes[prefix + norm + '/Dense_0/' + name] = layers + tail


def train_filter():
    projection = PathRegex(r'PaliGemma/llm/(final_norm_1|layers/pre_(attention|ffw)_norm_1)/Dense_0/(bias|kernel)')
    return nnx.All(nnx.Param, nnx.Any(projection, PathRegex(r'count_condition/.*')))


def leaves(tree):
    return {'/'.join(str(k.key) for k in path): value for path, value in
            jax.tree_util.tree_flatten_with_path(tree.to_pure_dict())[0]}


def validate(tree):
    named = leaves(tree)
    assert {k:v.shape for k,v in named.items() if not k.startswith('count_condition/')} == shapes
    assert sum(x.size for x in named.values()) == 116574624
    assert len(named) == 11
    return named


def digest(tree):
    h = hashlib.sha256()
    for k,v in sorted(validate(tree).items()):
        h.update(k.encode())
        h.update(np.asarray(v).tobytes())
    return h.hexdigest()


def save(path, state):
    named = validate(state)
    np.savez(path, **{k:np.asarray(v, np.float32) for k,v in named.items()})


def load(model, path):
    state = nnx.state(model, train_filter())
    named = validate(state)
    params = state.to_pure_dict()
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(named)
        for k,target in named.items():
            array = archive[k]
            assert array.shape == target.shape and np.isfinite(array).all()
            branch = params
            keys = k.split('/')
            for part in keys[:-1]:
                branch = branch[part]
            branch[keys[-1]] = jnp.asarray(array, dtype=target.dtype)
    state.replace_by_pure_dict(params)
    nnx.update(model, state)


def routed(active, original, key, obs, **kwargs):
    gate = np.asarray(obs.decision_active, dtype=bool)
    if gate.all():
        return active(key, obs, **kwargs)
    if not gate.any():
        return original(key, obs, **kwargs)
    return jnp.where(jnp.asarray(gate)[:,None,None], active(key,obs,**kwargs), original(key,obs,**kwargs))

from common import *
import copy
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.shared.nnx_utils import PathRegex


def train_filter():
    return nnx.All(nnx.Param, nnx.Any(PathRegex(r'PaliGemma/llm/.*_1(?:/.*)?'),
        PathRegex(r'(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out)/.*')))


def leaves(state):
    return {'/'.join(str(k.key) for k in path): value
        for path, value in jax.tree_util.tree_flatten_with_path(state.to_pure_dict())[0]}


def save_weights(path, state):
    with Path(str(path)+'.tmp').open('wb') as f:
        np.savez(f, **{k:np.asarray(v) for k,v in leaves(state).items()})
    Path(str(path)+'.tmp').replace(path)


def load_weights(model, path):
    state = nnx.state(model, train_filter())
    target = state.to_pure_dict()
    named = leaves(state)
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == set(named)
        for name, old in named.items():
            value = arrays[name]
            assert value.shape == old.shape and np.isfinite(value.astype(np.float32)).all()
            keys = name.split('/')
            branch = target
            for key in keys[:-1]:
                branch = branch[key]
            branch[keys[-1]] = jnp.asarray(value, dtype=old.dtype)
    state.replace_by_pure_dict(target)
    nnx.update(model, state)


def build_policy():
    from openpi.models import model as model_lib
    from openpi import transforms
    from mme_vla_suite.policies.policy import MME_VLA_Policy
    cfg, dc, output = data_contract()
    model = cfg.model.load(model_lib.restore_params(CHECKPOINT/'params', dtype=jnp.bfloat16))
    model.eval()
    policy = MME_VLA_Policy(model,
        transforms=[*dc.data_transforms.inputs, transforms.Normalize(dc.norm_stats,
            use_quantiles=dc.use_quantile_norm), *dc.model_transforms.inputs],
        output_transforms=[output], norm_stats=dc.norm_stats, use_quantiles=dc.use_quantile_norm)
    return model, policy, output


def session(policy, noise_seed):
    from mme_vla_suite.shared.mem_buffer import MemoryBuffer
    p = copy.copy(policy)
    p.mem_buffer = MemoryBuffer(num_views=policy.config.num_views,
        img_emb_dim=policy.mem_buffer.img_emb_dim, pos_emb_dim=policy.mem_buffer.pos_emb_dim,
        state_emb_dim=policy.mem_buffer.state_emb_dim)
    assert p.config.num_views == 1
    p.mem_buffer.vision_enc = policy._vision_encode
    p.mem_buffer.pos_emb_dict = policy.mem_buffer.pos_emb_dict
    p.step_idx = -1
    p.exec_start_idx = 30
    p._rng = jax.random.key(noise_seed)
    return p


def add_frames(policy, images, states):
    assert len(images) == len(states)
    for start in range(0, len(images), 16):
        ims = np.asarray(images[start:start+16], np.uint8)[:,None]
        qs = np.asarray(states[start:start+16], np.float32)
        n = len(ims)
        if n < 16:
            ims = np.concatenate([ims, np.repeat(ims[-1:], 16-n, 0)])
            qs = np.concatenate([qs, np.repeat(qs[-1:], 16-n, 0)])
        ids = list(range(policy.step_idx+1, policy.step_idx+17))
        policy.mem_buffer.add_buffer(ims, qs, ids)
        for i in ids[n:]:
            del policy.mem_buffer._history_feats[i]
        policy.step_idx += n


def expose_loss_components(model):
    import inspect
    import textwrap
    cls = type(model)
    source = textwrap.dedent(inspect.getsource(cls.compute_loss))
    old = 'return jnp.mean(jnp.square(v_t - u_t), axis=-1), stats'
    assert source.count(old) == 1
    scope = dict(vars(sys.modules[cls.__module__]))
    exec(compile(source.replace(old, 'return jnp.square(v_t - u_t), stats'), __file__, 'exec'), scope)
    cls.compute_loss = scope['compute_loss']

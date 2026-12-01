"""A6-v3: A5 direct geometry and PH-FM, plus exactly four causal memory writes.

The online state is a four-frame buffer, NEVER a persistent fast-weight matrix.
Both output projections start at zero; prefix length is A5 base length + 2.
"""
from __future__ import annotations
import dataclasses
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models import model as api, pi0, pi0_config
from phys_ttt_pi0 import rm75_fk, encode_physttt_state, BASKET_POS_M, PhysTTTPi0, PhysTTTPi0Config

LENGTH, FAST_DIM, PROPRIO_DIM, VISUAL_DIM = 4, 64, 23, 96
FULL_DIM, REL_DIM = 80, 128
ANCHOR_CHANNELS = np.r_[8:12, 13:20, 23:27]


def encode_frame(norm, raw, prev, info, kind, stats):
    state = encode_physttt_state(norm, raw, prev, info['center_m'], info['radius_m'],
                                 info.get('neighbors', []), kind, stats)
    tcp, rot = rm75_fk(raw[:7])
    previous, _ = rm75_fk(prev[:7])
    velocity = np.clip((tcp - previous) / .03, -3.5, 3.5)
    basket = np.clip((BASKET_POS_M - tcp) / .5, -3.5, 3.5)
    proprio = np.concatenate([norm, tcp, rot[:, :2].reshape(-1), velocity, basket]).astype(np.float32)
    assert proprio.shape == (PROPRIO_DIM,)
    return state, proprio


def pooled_rgb(images):
    """Two views -> 4x4 spatial RGB pooling each, without historical ViT passes."""
    x = np.asarray(images, dtype=np.float32)
    v, h, w, c = x.shape
    return x.reshape(v, 4, h//4, 4, w//4, c).mean(axis=(2,4)).reshape(-1)


def full_features(state):
    """Exactly A5's 80-D relative/Fourier features, including the direct path."""
    freqs = jnp.pi * 2. ** jnp.arange(4, dtype=jnp.float32)
    angles = state[..., 13:19, None] * freqs
    pe = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], -1).reshape(*state.shape[:-1], 48)
    return jnp.concatenate([state, pe * state[..., 12:13]], -1)


class SlidingWindowBuffer:
    """Host-side episode buffer. Call push ONCE per policy invocation (every 4 environment steps).

    reset=True clears history and fills all four slots with the current frame,
    matching training's left padding at episode frame zero. No W is retained.
    """
    def __init__(self, L=4):
        if L != LENGTH:
            raise ValueError('A6-v3 requires L=4')
        self.frames = []

    def push(self, frame, *, reset=False):
        frame = {k: np.asarray(v, dtype=np.float32).copy() for k, v in frame.items()}
        if set(frame) != {'state', 'proprio', 'visual', 'observed'}:
            raise ValueError('Frame requires state, proprio, visual, observed')
        batch = frame['state'].shape[0]
        for k, shape in dict(state=(batch,32), proprio=(batch,23), visual=(batch,96), observed=(batch,)).items():
            if frame[k].shape != shape:
                raise ValueError(f'{k} shape {frame[k].shape} != {shape}')
        if reset or not self.frames:
            self.frames = [frame] * LENGTH
        else:
            if self.frames[-1]['state'].shape != frame['state'].shape:
                raise ValueError('Batch size changed; reset the buffer')
            self.frames = self.frames[1:] + [frame]
        return {k: np.stack([f[k] for f in self.frames], axis=1) for k in frame}


class SeqMemory(nnx.Module):
    def __init__(self, action_width, prefix_width, *, rngs):
        self.rel_enc = nnx.Linear(FULL_DIM, REL_DIM, rngs=rngs)
        self.w0 = nnx.Param(jax.random.normal(rngs.params(), (FAST_DIM, FAST_DIM)) * .02)
        self.pq = nnx.Linear(PROPRIO_DIM, FAST_DIM, rngs=rngs)
        self.pk = nnx.Linear(FULL_DIM, FAST_DIM, rngs=rngs)
        self.pv = nnx.Linear(FULL_DIM, FAST_DIM, rngs=rngs)
        self.visual = nnx.Linear(VISUAL_DIM, FAST_DIM, rngs=rngs)
        self.write_hidden = nnx.Linear(PROPRIO_DIM + FAST_DIM, FAST_DIM, rngs=rngs)
        self.write_gate = nnx.Linear(FAST_DIM, 1, rngs=rngs)
        self.check_hidden = nnx.Linear(REL_DIM + 2 * FAST_DIM + PROPRIO_DIM, FAST_DIM, rngs=rngs)
        self.check_out = nnx.Linear(FAST_DIM, 3, rngs=rngs)
        self.phase_proj = nnx.Linear(REL_DIM, FAST_DIM, rngs=rngs)
        zero = nnx.initializers.zeros_init()
        self.out_adarms = nnx.Linear(REL_DIM + 2 * FAST_DIM, action_width,
                                    kernel_init=zero, bias_init=zero, rngs=rngs)
        self.out_prefix = nnx.Linear(REL_DIM + FAST_DIM, 2 * prefix_width,
                                    kernel_init=zero, bias_init=zero, rngs=rngs)
        self.prefix_width = prefix_width

    def prior(self, batch_size):
        return jnp.broadcast_to(self.w0.value, (batch_size, FAST_DIM, FAST_DIM))

    def recurrence(self, w, k, v, gamma):
        err = jnp.einsum('bij,bj->bi', w, k) - v
        g = gamma[:, None, None]
        candidate = (1. - .02*g)*w + .02*g*self.w0.value - .08*g*err[:, :, None]*k[:, None, :]
        return jnp.where(g == 0, w, candidate)

    def cell(self, w, inputs):
        state, proprio, visual, observed, override = inputs
        full = full_features(state)
        q, k, v = self.pq(proprio), self.pk(full), self.pv(full)
        k = k / jnp.maximum(jnp.linalg.norm(k, axis=-1, keepdims=True), 1e-6)
        vis = nnx.swish(self.visual(visual))
        gate_h = nnx.swish(self.write_hidden(jnp.concatenate([proprio, vis], -1)))
        logit = self.write_gate(gate_h)[..., 0]
        # No state, anchor validity, memory, key or value can reach the write gate.
        gamma = jnp.where(jnp.isnan(override), jax.nn.sigmoid(logit), override)
        w = self.recurrence(w, k, v, gamma)
        memory = nnx.swish(jnp.einsum('bij,bj->bi', w, q))
        return w, (memory, gamma, logit, k, v, w)

    def scan(self, sequence, *, gate_override=None):
        state = sequence['state']
        if state.ndim != 3 or state.shape[1:] != (LENGTH, 32):
            raise ValueError('Every forward must start at W0 and scan exactly L=4 frames')
        w = self.prior(state.shape[0])
        if gate_override is None:
            gate_override = jnp.full(state.shape[:2], jnp.nan)
        xs = (state, sequence['proprio'], sequence['visual'], sequence['observed'], gate_override)
        w, trace = jax.lax.scan(self.cell, w, jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), xs))
        memory, gamma, logits, keys, values, weights = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), trace)
        checks = self.check(memory[:, -1], sequence['proprio'][:, -1], sequence['visual'][:, -1], state[:, -1])
        checks.update(gamma_vis=gamma, vis_logits=logits)
        return w, memory[:, -1], checks, dict(memory=memory, keys=keys, values=values, weights=weights)

    def online_step(self, frame, buffer, *, reset=False):
        return self.scan(buffer.push(frame, reset=reset))

    def check(self, memory, proprio, visual, state):
        visual = nnx.swish(self.visual(visual))
        h_rel = nnx.swish(self.rel_enc(full_features(state)))
        h = nnx.swish(self.check_hidden(jnp.concatenate([h_rel, visual, memory, proprio], -1)))
        out = self.check_out(h)
        return dict(p_safe_close=jax.nn.sigmoid(out[:, 0]), p_phase=jax.nn.sigmoid(out[:, 1]),
                    d_pred=jax.nn.softplus(out[:, 2]), safe_logits=out[:, 0], phase_logits=out[:, 1])

    def inject(self, memory, checks, state):
        h_rel = nnx.swish(self.rel_enc(full_features(state)))
        phase_feat = checks['p_phase'][:, None] * nnx.swish(self.phase_proj(h_rel))
        pick = state[:, 12:13]
        adarms = self.out_adarms(jnp.concatenate([h_rel, memory, phase_feat], -1)) * pick
        prefix = self.out_prefix(jnp.concatenate([h_rel, memory], -1)).reshape(-1, 2, self.prefix_width)
        return adarms, prefix * pick[:, None, :]


@dataclasses.dataclass(frozen=True)
class SeqPhysTTTPi0Config(PhysTTTPi0Config):
    # A5 PH-FM backbone; v3 owns the replacement dual-path adapter.
    use_physttt: bool = False
    use_rel_prefix: bool = False
    pi05: bool = True
    gripper_weight: float = 2.
    horizon_decay: float = .12
    velocity_weight: float = .15

    def create(self, rng):
        return SeqPhysTTTPi0(self, rngs=nnx.Rngs(rng))


class SeqPhysTTTPi0(PhysTTTPi0):
    def __init__(self, config, rngs):
        if not config.pi05:
            raise ValueError('A6-v3 requires pi05=True')
        super().__init__(config, rngs=rngs)
        from openpi.models.gemma import get_config
        self.seq = SeqMemory(self.action_in_proj.out_features, get_config(config.paligemma_variant).width, rngs=rngs)
        self.gripper_weight, self.horizon_decay, self.velocity_weight = config.gripper_weight, config.horizon_decay, config.velocity_weight

    def conditioned_prefix(self, observation, prefix_delta):
        tokens, mask, ar = super().embed_prefix(observation)
        tokens = jnp.concatenate([tokens, prefix_delta.astype(tokens.dtype)], axis=1)
        mask = jnp.concatenate([mask, jnp.ones((tokens.shape[0], 2), dtype=jnp.bool_)], axis=1)
        ar = jnp.concatenate([ar, jnp.array([False, False], dtype=jnp.bool_)], axis=0)
        return tokens, mask, ar

    def flow(self, observation, x_t, time, adarms_delta, prefix_delta):
        prefix, pm, pa = self.conditioned_prefix(observation, prefix_delta)
        suffix, sm, sa, cond = super().embed_suffix(observation, x_t, time)
        cond = cond + adarms_delta.astype(cond.dtype)
        mask = jnp.concatenate([pm, sm], 1)
        ar = jnp.concatenate([pa, sa], 0)
        (_, out), _ = self.PaliGemma.llm([prefix, suffix], mask=pi0.make_attn_mask(mask, ar),
                                       positions=jnp.cumsum(mask, 1)-1, adarms_cond=[None, cond])
        return self.action_out_proj(out[:, -self.action_horizon:])

    def compute_loss(self, rng, observation, actions, *, sequence, labels, train=False,
                     gate_override=None, return_metrics=False):
        pr, nr, tr = jax.random.split(rng, 3)
        # Cutout is applied to raw RGB by the sampler, before standard A5 augmentation.
        observation = api.preprocess_observation(pr, observation, train=train)
        _, memory, checks, _ = self.seq.scan(sequence, gate_override=gate_override)
        ad, pd = self.seq.inject(memory, checks, sequence['state'][:, -1])
        time = jax.random.beta(tr, 1.5, 1, actions.shape[:-2]) * .999 + .001
        phys = (jnp.arange(self.action_dim) < 8).astype(actions.dtype)
        noise = jax.random.normal(nr, actions.shape) * phys
        x = (time[:, None, None] * noise + (1.-time[:, None, None]) * actions) * phys
        target = (noise - actions) * phys
        prediction = self.flow(observation, x, time, ad, pd)
        dw = jnp.array([1.,1.,1.,1.,1.,1.,1.,self.gripper_weight]); dw /= dw.mean()
        hw = jnp.exp(-self.horizon_decay*jnp.arange(self.action_horizon)); hw /= hw.mean()
        error = prediction[..., :8] - target[..., :8]
        pos = jnp.mean(error**2 * dw, -1)
        vel = jnp.mean((error[:,1:]-error[:,:-1])**2 * dw, -1)
        ph = jnp.mean((pos + self.velocity_weight*jnp.pad(vel, ((0,0),(0,1)))) * hw, -1)
        vis = jnp.mean(optax.sigmoid_binary_cross_entropy(checks['vis_logits'], labels['vis']), -1)
        safe = optax.sigmoid_binary_cross_entropy(checks['safe_logits'], labels['safe']) * labels['pick']
        phase = optax.sigmoid_binary_cross_entropy(checks['phase_logits'], labels['phase']) * labels['pick']
        dist = optax.huber_loss(checks['d_pred'], labels['dist'], delta=.1) * labels['pick']
        total = ph + .02*vis + .02*safe + .015*phase + .02*dist
        metrics = dict(loss=total, loss_ph_fm=ph, loss_vis=vis, loss_safe=safe, loss_phase=phase,
                       loss_dist=dist, gamma_vis=checks['gamma_vis'].mean(-1),
                       p_safe_close=checks['p_safe_close'], p_phase=checks['p_phase'], d_pred=checks['d_pred'])
        gamma = checks['gamma_vis']
        metrics.update(gamma_vis_min=gamma.min(-1), gamma_vis_max=gamma.max(-1),
                       gamma_vis_std=gamma.std(-1), y_vis=labels['vis'].mean(-1),
                       y_safe_close=labels['safe'], y_vis_last=labels['vis'][:, -1],
                       gamma_vis_last=gamma[:, -1])
        return (total, metrics) if return_metrics else total

    def sample_actions_online(self, rng, observation, frame, buffer, *, reset=False, **kwargs):
        """Host helper; persist buffer, never persist W. For JIT call sample_actions."""
        sequence = buffer.push(frame, reset=reset)
        return self.sample_actions(rng, observation, sequence=sequence, **kwargs)

    def sample_actions(self, rng, observation, *, sequence, num_steps=10, noise=None, return_state=False):
        """Training and inference share seq.scan: W0 -> W1 -> W2 -> W3 -> W4.

        Updates happen once per camera observation, outside the denoising loop.
        Returned state is the frame sequence; no cumulative W API is exposed.
        """
        observation = api.preprocess_observation(None, observation, train=False)
        _, m, checks, _ = self.seq.scan(sequence)
        ad, pd = self.seq.inject(m, checks, sequence['state'][:, -1])
        prefix, pm, pa = self.conditioned_prefix(observation, pd)
        _, cache = self.PaliGemma.llm([prefix, None], mask=pi0.make_attn_mask(pm, pa), positions=jnp.cumsum(pm,1)-1)
        b = observation.state.shape[0]
        mask = (jnp.arange(self.action_dim) < 8).astype(jnp.float32)
        if noise is None:
            noise = jax.random.normal(rng, (b,self.action_horizon,self.action_dim))
        def step(i, x):
            t = jnp.full((b,), 1.-i/num_steps)
            suffix, sm, sa, cond = super(SeqPhysTTTPi0,self).embed_suffix(observation, x*mask, t)
            attention = jnp.concatenate([jnp.broadcast_to(pm[:,None], (b,sm.shape[1],pm.shape[1])), pi0.make_attn_mask(sm,sa)], -1)
            (_, out), _ = self.PaliGemma.llm([None,suffix],mask=attention,
                positions=jnp.sum(pm,-1)[:,None]+jnp.cumsum(sm,1)-1,kv_cache=cache,
                adarms_cond=[None,cond+ad.astype(cond.dtype)])
            return (x-self.action_out_proj(out[:,-self.action_horizon:])/num_steps)*mask
        actions = jax.lax.fori_loop(0,num_steps,step,noise*mask)
        return (actions,sequence,checks) if return_state else actions

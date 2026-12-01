"""A6: causal matrix fast weights, learned physical checks and identity-safe pi0.5 injection."""
from __future__ import annotations
import dataclasses
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models import model as api, pi0, pi0_config
from phys_ttt_reference import rm75_fk, encode_physttt_state, BASKET_POS_M

LENGTH, FAST_DIM, PROPRIO_DIM, VISUAL_DIM = 4, 64, 23, 96
FULL_DIM = 81
ANCHOR_CHANNELS = np.r_[8:12, 13:20, 23:27]


def encode_frame(norm, raw, prev, info, kind, stats):
    state = encode_physttt_state(norm, raw, prev, info['center_m'], info['radius_m'],
                                 info.get('neighbors', []), kind, stats)
    # Legacy geometric write/phase gates must never enter the network.
    state[27:29] = 0
    tcp, rot = rm75_fk(raw[:7])
    previous, _ = rm75_fk(prev[:7])
    velocity = np.clip((tcp - previous) / .03, -3.5, 3.5)
    basket = np.clip((BASKET_POS_M - tcp) / .5, -3.5, 3.5)
    state[20:23] = basket
    proprio = np.concatenate([norm, tcp, rot[:, :2].reshape(-1), velocity, basket]).astype(np.float32)
    assert proprio.shape == (PROPRIO_DIM,)
    return state, proprio


def pooled_rgb(images):
    """Two views -> 4x4 spatial RGB pooling each, without historical ViT passes."""
    x = np.asarray(images, dtype=np.float32)
    v, h, w, c = x.shape
    return x.reshape(v, 4, h//4, 4, w//4, c).mean(axis=(2,4)).reshape(-1)


def full_features(state, observed):
    freqs = jnp.pi * 2. ** jnp.arange(4, dtype=jnp.float32)
    angles = state[..., 13:19, None] * freqs
    pe = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], -1).reshape(*state.shape[:-1], 48)
    pe = pe * observed[..., None]
    return jnp.concatenate([state, pe, 1. - observed[..., None]], -1)


class SeqMemory(nnx.Module):
    def __init__(self, action_width, prefix_width, *, rngs):
        self.w0 = nnx.Param(jax.random.normal(rngs.params(), (FAST_DIM, FAST_DIM)) * .02)
        self.pq = nnx.Linear(PROPRIO_DIM, FAST_DIM, rngs=rngs)
        self.pk = nnx.Linear(FULL_DIM, FAST_DIM, rngs=rngs)
        self.pv = nnx.Linear(FULL_DIM, FAST_DIM, rngs=rngs)
        self.visual = nnx.Linear(VISUAL_DIM, FAST_DIM, rngs=rngs)
        self.write_hidden = nnx.Linear(FULL_DIM + 2 * FAST_DIM, FAST_DIM, rngs=rngs)
        self.write_gate = nnx.Linear(FAST_DIM, 1, rngs=rngs)
        self.check_hidden = nnx.Linear(2 * FAST_DIM + PROPRIO_DIM, FAST_DIM, rngs=rngs)
        self.check_out = nnx.Linear(FAST_DIM, 3, rngs=rngs)
        self.phase_proj = nnx.Linear(FAST_DIM, FAST_DIM, rngs=rngs)
        zero = nnx.initializers.zeros_init()
        self.out_adarms = nnx.Linear(FAST_DIM, action_width, kernel_init=zero, bias_init=zero, rngs=rngs)
        self.out_prefix = nnx.Linear(FAST_DIM, 2 * prefix_width, kernel_init=zero, bias_init=zero, rngs=rngs)
        self.prefix_width = prefix_width

    def reset_memory(self, batch_size, previous=None, reset_mask=None):
        prior = jnp.broadcast_to(self.w0.value, (batch_size, FAST_DIM, FAST_DIM))
        if previous is None or reset_mask is None:
            return prior
        return jnp.where(reset_mask[:, None, None], prior, previous)

    def recurrence(self, w, k, v, gamma):
        barrier = jax.lax.optimization_barrier
        prediction = barrier(jnp.einsum('bij,bj->bi', w, k))
        err = barrier(prediction - jax.lax.stop_gradient(v))
        g = gamma[:, None, None]
        decay = barrier(.02*g)
        keep = barrier(barrier(1.-decay)*w)
        prior = barrier(decay*self.w0.value)
        write = barrier(barrier(barrier(.08*g)*err[:, :, None])*k[:, None, :])
        candidate = barrier(keep+prior)-write
        # An exact identity branch also prevents signed-zero/fusion differences at gamma=0.
        return jnp.where(g == 0, w, candidate)

    def cell(self, w, inputs):
        state, proprio, visual, observed, override = inputs
        full = full_features(state, observed)
        q, k, v = self.pq(proprio), self.pk(full), self.pv(full)
        k = k / jnp.maximum(jnp.linalg.norm(k, axis=-1, keepdims=True), 1e-6)
        vis = nnx.swish(self.visual(visual))
        # v enters the learned gate, preserving a real action meta-gradient to P_V
        # while the recurrence reconstruction target remains stop_gradient(v).
        gate_h = nnx.swish(self.write_hidden(jnp.concatenate([full, v, vis], -1)))
        logit = self.write_gate(gate_h)[..., 0]
        gamma = jnp.where(jnp.isnan(override), jax.nn.sigmoid(logit), override)
        w = self.recurrence(w, k, v, gamma)
        memory = nnx.swish(jnp.einsum('bij,bj->bi', w, q))
        return w, (memory, gamma, logit, k, v)

    def scan(self, sequence, w=None, gate_override=None):
        state = sequence['state']
        if w is None:
            w = self.reset_memory(state.shape[0])
        if gate_override is None:
            gate_override = jnp.full(state.shape[:2], jnp.nan)
        xs = (state, sequence['proprio'], sequence['visual'], sequence['observed'], gate_override)
        w, trace = jax.lax.scan(self.cell, w, jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), xs))
        trace = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), trace)
        memory, gamma, logits, keys, values = trace
        checks = self.check(memory[:, -1], sequence['proprio'][:, -1], sequence['visual'][:, -1])
        checks.update(gamma_vis=gamma, vis_logits=logits)
        return w, memory[:, -1], checks, dict(memory=memory, keys=keys, values=values)

    def online_step(self, frame, w=None, *, reset_mask=None, gate_override=None):
        if reset_mask is not None:
            w = self.reset_memory(frame['state'].shape[0], w, reset_mask)
        seq = jax.tree.map(lambda x: x[:, None], frame)
        override = None if gate_override is None else gate_override[:, None]
        return self.scan(seq, w, override)

    def check(self, memory, proprio, visual):
        visual = nnx.swish(self.visual(visual))
        h = nnx.swish(self.check_hidden(jnp.concatenate([visual, memory, proprio], -1)))
        out = self.check_out(h)
        return dict(p_safe_close=jax.nn.sigmoid(out[:, 0]), p_phase=jax.nn.sigmoid(out[:, 1]),
                    d_pred=jax.nn.softplus(out[:, 2]), safe_logits=out[:, 0], phase_logits=out[:, 1])

    def inject(self, memory, checks):
        h = memory + checks['p_phase'][:, None] * nnx.swish(self.phase_proj(memory))
        return self.out_adarms(h), self.out_prefix(h).reshape(-1, 2, self.prefix_width)


@dataclasses.dataclass(frozen=True)
class SeqPhysTTTPi0Config(pi0_config.Pi0Config):
    pi05: bool = True
    gripper_weight: float = 2.
    horizon_decay: float = .12
    velocity_weight: float = .15

    def create(self, rng):
        return SeqPhysTTTPi0(self, rngs=nnx.Rngs(rng))


class SeqPhysTTTPi0(pi0.Pi0):
    def __init__(self, config, rngs):
        if not config.pi05:
            raise ValueError('A6 requires pi05=True')
        super().__init__(config, rngs)
        from openpi.models.gemma import get_config
        self.seq = SeqMemory(self.action_in_proj.out_features, get_config(config.paligemma_variant).width, rngs=rngs)
        self.gripper_weight, self.horizon_decay, self.velocity_weight = config.gripper_weight, config.horizon_decay, config.velocity_weight

    def reset_memory(self, batch_size, previous=None, reset_mask=None):
        return self.seq.reset_memory(batch_size, previous, reset_mask)

    def online_step(self, frame, w=None, *, reset_mask=None, gate_override=None):
        return self.seq.online_step(frame, w, reset_mask=reset_mask, gate_override=gate_override)

    def conditioned_prefix(self, observation, prefix_delta):
        tokens, mask, ar = super().embed_prefix(observation)
        # Two learned residual prefix tokens occupy existing image-prefix positions.
        # Appending even zero tokens would change softmax normalization at step zero.
        tokens = tokens.at[:, :2].add(prefix_delta.astype(tokens.dtype))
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
        # Geometric/color augmentation must not repaint the supervised black cutout.
        observation = api.preprocess_observation(pr, observation, train=False)
        _, memory, checks, _ = self.seq.scan(sequence, gate_override=gate_override)
        ad, pd = self.seq.inject(memory, checks)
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
        total = ph + .05*vis + .05*safe + .03*phase + .05*dist
        metrics = dict(loss=total, loss_ph_fm=ph, loss_vis=vis, loss_safe=safe, loss_phase=phase,
                       loss_dist=dist, gamma_vis=checks['gamma_vis'].mean(-1),
                       p_safe_close=checks['p_safe_close'], p_phase=checks['p_phase'], d_pred=checks['d_pred'])
        return (total, metrics) if return_metrics else total

    def sample_actions(self, rng, observation, *, sequence=None, frame=None, memory=None,
                       reset_mask=None, num_steps=10, noise=None, return_state=False):
        """Supply frame+memory online; reset_mask marks episode/retry boundaries.

        Memory updates ONCE per camera frame, never once per ODE denoising step.
        """
        observation = api.preprocess_observation(None, observation, train=False)
        if frame is not None:
            w, m, checks, _ = self.online_step(frame, memory, reset_mask=reset_mask)
        elif sequence is not None:
            w, m, checks, _ = self.seq.scan(sequence, memory)
        else:
            raise ValueError('Pass causal sequence or frame with explicit online memory')
        ad, pd = self.seq.inject(m, checks)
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
        return (actions,w,checks) if return_state else actions

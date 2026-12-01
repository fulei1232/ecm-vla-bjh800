"""PhysTTT-Rel-pi0.5: Physically-Gated & Kinematics-Transported Fast-Weight Memory VLA.

Unifies:
1. Exact analytical RM75-B Forward Kinematics transport -> Ego-Relative TCP Target & Neighbor Geometry (Rel-ANC-K).
2. Observability & Event-Gated Functional Fast-Weight Test-Time Training (PhysTTT: write-freeze under self-occlusion, phase transition on grasp/transport).
3. Dual-path injection: (a) 2 Relational-Memory Prefix Tokens in PaliGemma KV cache + (b) Fast-Weight AdaRMS modulation in Action Expert.
4. ODE-Masked Physical-Horizon Flow Matching (PH-FM) in both training and denoising ODE sampling.
"""

from __future__ import annotations

import dataclasses
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config

PHYSICAL_DIM = 8
FOURIER_BANDS = 4
# 32 state + 24 Fourier(TCP-local target) + 24 Fourier(World target-to-TCP) = 80 dims
PHYSTTT_FEAT_DIM = 32 + 2 * (2 * 3 * FOURIER_BANDS)
TTT_FAST_DIM = 128
BASKET_POS_M = np.array([-0.05, -0.75, 0.48], dtype=np.float64)


# Exact analytical RM75-B kinematic chain (verified < 3.6e-16 m vs MuJoCo 3.12)
def _quat_to_mat(q):
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


_RM75_LINKS = (
    (np.array([0.15, -0.51, 0.46]), _quat_to_mat([1.0, 0.0, 0.0, 0.0]), None),
    (np.array([0.0, 0.0, 0.2405]),  _quat_to_mat([1.0, 0.0, 0.0, 0.0]), 0),
    (np.array([0.0, 0.0, 0.0]),     _quat_to_mat([0.7071054811853503, -0.7071080811853547, 0.0, 0.0]), 1),
    (np.array([0.0, -0.256, 0.0]),  _quat_to_mat([0.7071054811853503,  0.7071080811853547, 0.0, 0.0]), 2),
    (np.array([0.0, 0.0, 0.0]),     _quat_to_mat([0.7071054811853503, -0.7071080811853547, 0.0, 0.0]), 3),
    (np.array([0.0, -0.21, 0.0]),   _quat_to_mat([0.7071054811853503,  0.7071080811853547, 0.0, 0.0]), 4),
    (np.array([0.0, 0.0, 0.0]),     _quat_to_mat([0.7071054811853503, -0.7071080811853547, 0.0, 0.0]), 5),
    (np.array([0.0, -0.144, 0.0]),  _quat_to_mat([0.7071054811853503,  0.7071080811853547, 0.0, 0.0]), 6),
    (np.array([0.0, 0.0, 0.132]),   _quat_to_mat([0.7071067811865476,  0.7071067811865476, 0.0, 0.0]), None),
)


def rm75_fk(q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (tcp_pos_m [3], tcp_rot_mat [3, 3]) in world frame from 7 joint angles (rad)."""
    pos = np.zeros(3, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    for b_pos, b_rot, j_idx in _RM75_LINKS:
        pos = pos + rot @ b_pos
        rot = rot @ b_rot
        if j_idx is not None:
            th = float(q7[j_idx])
            c, s = np.cos(th), np.sin(th)
            rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rot = rot @ rz
    return pos, rot


def encode_physttt_state(
    state_norm_8: np.ndarray,
    raw_state_8: np.ndarray,
    prev_raw_state_8: np.ndarray | None,
    center_m: np.ndarray | list[float] | None,
    radius_m: float | None,
    neighbors: list | None,
    skill: str,
    geo_stats: dict,
    *,
    is_occluded: bool = False,
    contact_active: bool | None = None,
    rng: np.random.Generator | None = None,
    center_jitter_m: float = 0.0,
    radius_jitter_m: float = 0.0,
    neighbor_drop_prob: float = 0.0,
) -> np.ndarray:
    """Pack the 32-D Kinematics-Transported & Physical-Event State Tensor (training & inference)."""
    out = np.zeros((32,), dtype=np.float32)
    out[:PHYSICAL_DIM] = np.asarray(state_norm_8, dtype=np.float32)

    raw_s = np.asarray(raw_state_8, dtype=np.float64)
    tcp_pos, tcp_rot = rm75_fk(raw_s[:7])
    if prev_raw_state_8 is not None:
        prev_tcp, _ = rm75_fk(np.asarray(prev_raw_state_8, dtype=np.float64)[:7])
        tcp_vel = (tcp_pos - prev_tcp) / 0.03
    else:
        tcp_vel = np.zeros(3, dtype=np.float64)
    out[29:32] = np.clip(tcp_vel, -3.5, 3.5).astype(np.float32)

    if skill != 'S' or center_m is None:
        return out

    c = np.asarray(center_m, dtype=np.float64).copy()
    r = float(radius_m if radius_m is not None else geo_stats['radius_mean'])
    if rng is not None and center_jitter_m > 0.0:
        c = c + rng.normal(0.0, center_jitter_m, size=(3,))
    if rng is not None and radius_jitter_m > 0.0:
        r = float(np.clip(r + rng.normal(0.0, radius_jitter_m), 0.015, 0.060))

    c_mean = np.asarray(geo_stats['center_mean'], dtype=np.float64)
    c_std = np.asarray(geo_stats['center_std'], dtype=np.float64)
    out[8:11] = np.clip((c - c_mean) / c_std, -3.5, 3.5).astype(np.float32)
    out[11] = float(np.clip((r - float(geo_stats['radius_mean'])) / float(geo_stats['radius_std']), -3.5, 3.5))
    out[12] = 1.0

    # 1. Kinematics-transported Ego-Relative Target Displacement in TCP frame & World frame
    delta_world = c - tcp_pos
    dist_t = float(np.linalg.norm(delta_world))
    delta_tcp = tcp_rot.T @ delta_world
    out[13:16] = np.clip(delta_tcp / 0.25, -3.5, 3.5).astype(np.float32)
    out[16:19] = np.clip(delta_world / 0.25, -3.5, 3.5).astype(np.float32)
    out[19] = float(np.clip((dist_t - r) / 0.25, -1.0, 3.5))

    # 2. TCP-to-Basket Transport Vector
    delta_basket = (BASKET_POS_M - tcp_pos) / 0.50
    out[20:23] = np.clip(delta_basket, -3.5, 3.5).astype(np.float32)

    # 3. Nearest Neighbor Obstacle Vector in TCP frame + Clearance Margin (Rel-ANC-K)
    best_margin = 0.30
    best_n_tcp = np.zeros(3, dtype=np.float64)
    if neighbors:
        for item in neighbors:
            if rng is not None and neighbor_drop_prob > 0.0 and rng.random() < neighbor_drop_prob:
                continue
            nc = np.asarray(item[0], dtype=np.float64)
            nr = float(item[1])
            if rng is not None and center_jitter_m > 0.0:
                nc = nc + rng.normal(0.0, center_jitter_m, size=(3,))
            nd_world = nc - tcp_pos
            nd = float(np.linalg.norm(nd_world))
            if nd < 0.015:
                continue  # Ignore if identical to target
            margin = nd - nr - 0.035
            if margin < best_margin:
                best_margin = margin
                best_n_tcp = tcp_rot.T @ nd_world
    out[23:26] = np.clip(best_n_tcp / 0.25, -3.5, 3.5).astype(np.float32)
    out[26] = float(np.clip(best_margin / 0.15, -2.0, 2.0))

    # 4. Physical Observability Gate gamma_vis(t) in [0, 1] (Write-Freeze under self-occlusion)
    if is_occluded:
        gamma_vis = 0.05
    else:
        # Smooth sigmoid: 1.0 in far/mid approach (>120mm), freezes toward 0.0 inside <85mm self-occlusion zone
        gamma_vis = float(1.0 / (1.0 + np.exp(-(dist_t - 0.085) / 0.020)))
    out[27] = float(np.clip(gamma_vis, 0.0, 1.0))

    # 5. Physical Contact / Grasp-Transport Phase Gate gamma_phase(t) in [0, 1]
    if contact_active is not None:
        gamma_phase = 1.0 if contact_active else 0.0
    else:
        jaw_norm = float(raw_s[7])
        # Jaw closed (< 0.45) after approaching target or transporting toward basket (y < -0.35)
        gamma_phase = 1.0 if (jaw_norm < 0.45 and (dist_t < 0.11 or tcp_pos[1] < -0.32)) else 0.0
    out[28] = float(gamma_phase)
    return out


@dataclasses.dataclass(frozen=True)
class PhysTTTPi0Config(pi0_config.Pi0Config):
    use_physttt: bool = True
    use_rel_prefix: bool = True
    use_ph_fm: bool = True
    disable_vis_gate: bool = False
    gripper_weight: float = 2.0
    horizon_decay: float = 0.12
    velocity_weight: float = 0.15

    @override
    def create(self, rng: jax.Array) -> 'PhysTTTPi0':
        return PhysTTTPi0(self, rngs=nnx.Rngs(rng))


class PhysTTTPi0(_pi0.Pi0):
    """OpenPI pi0.5 with Physically-Gated Fast-Weight TTT Memory + Kinematics-Transported Rel-ANC-K."""

    def __init__(self, config: PhysTTTPi0Config, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)
        self.use_physttt = bool(config.use_physttt)
        self.use_rel_prefix = bool(config.use_rel_prefix)
        self.use_ph_fm = bool(config.use_ph_fm)
        self.disable_vis_gate = bool(config.disable_vis_gate)
        self.gripper_weight = float(config.gripper_weight)
        self.horizon_decay = float(config.horizon_decay)
        self.velocity_weight = float(config.velocity_weight)

        if self.use_physttt:
            adarms_w = self.action_in_proj.out_features
            # Relational + Multi-scale Fourier feature encoder
            self.rel_enc = nnx.Linear(PHYSTTT_FEAT_DIM, TTT_FAST_DIM, rngs=rngs)
            # Functional Fast-Weight TTT projections (Q, K, V, meta-W0, phase-event injector)
            self.ttt_q = nnx.Linear(TTT_FAST_DIM, TTT_FAST_DIM, rngs=rngs)
            self.ttt_k = nnx.Linear(TTT_FAST_DIM, TTT_FAST_DIM, rngs=rngs)
            self.ttt_v = nnx.Linear(TTT_FAST_DIM, TTT_FAST_DIM, rngs=rngs)
            self.ttt_w0 = nnx.Linear(TTT_FAST_DIM, TTT_FAST_DIM, rngs=rngs)
            self.ttt_phase_proj = nnx.Linear(TTT_FAST_DIM, TTT_FAST_DIM, rngs=rngs)
            # Zero-initialized output projection into AdaRMS (exact pi05_base identity at step 0)
            self.ttt_out_adarms = nnx.Linear(
                TTT_FAST_DIM * 2,
                adarms_w,
                kernel_init=nnx.initializers.zeros_init(),
                bias_init=nnx.initializers.zeros_init(),
                rngs=rngs,
            )

        if self.use_rel_prefix:
            # Dual-path Relational Memory Prefix Tokens (Target+TTT Token & Neighbor+Basket Token)
            # PaliGemma width is 2048
            llm_w = 2048
            self.rel_prefix_in = nnx.Linear(PHYSTTT_FEAT_DIM, TTT_FAST_DIM, rngs=rngs)
            self.rel_prefix_out = nnx.Linear(
                TTT_FAST_DIM,
                2 * llm_w,
                kernel_init=nnx.initializers.zeros_init(),
                bias_init=nnx.initializers.zeros_init(),
                rngs=rngs,
            )

    def _build_rel_features(self, obs: _model.Observation) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        state = obs.state[:, :32].astype(jnp.float32)
        is_pick = state[:, 12:13]
        delta_tcp = state[:, 13:16]
        delta_world = state[:, 16:19]
        gamma_vis = is_pick if self.disable_vis_gate else state[:, 27:28] * is_pick
        gamma_phase = state[:, 28:29] * is_pick

        freqs = (2.0 ** jnp.arange(FOURIER_BANDS, dtype=jnp.float32)) * jnp.pi
        ang_tcp = delta_tcp[:, :, None] * freqs[None, None, :]
        f_tcp = jnp.concatenate([jnp.sin(ang_tcp), jnp.cos(ang_tcp)], axis=-1).reshape(state.shape[0], -1) * is_pick

        ang_w = delta_world[:, :, None] * freqs[None, None, :]
        f_w = jnp.concatenate([jnp.sin(ang_w), jnp.cos(ang_w)], axis=-1).reshape(state.shape[0], -1) * is_pick

        feat = jnp.concatenate([state, f_tcp, f_w], axis=-1)  # (B, 80)
        return feat, is_pick, gamma_vis, gamma_phase

    def _physttt_adarms_residual(self, obs: _model.Observation) -> jax.Array:
        feat, is_pick, gamma_vis, gamma_phase = self._build_rel_features(obs)
        h = nnx.swish(self.rel_enc(feat))  # (B, 128)

        # Functional Fast-Weight Test-Time Training with Observability Gate gamma_vis(t)
        q = self.ttt_q(h)
        k = self.ttt_k(h)
        v = self.ttt_v(h)
        # Base fast-weight prediction f_{W0}(k) and closed-form inner gradient
        pred_k = self.ttt_w0(k)
        err = pred_k - jax.lax.stop_gradient(v)  # Self-supervised reconstruction error (B, D)
        # Analytical fast-weight read after 1-step gated inner gradient descent:
        # W_t = W_0 - (eta * gamma_vis / D) * err^T * k  =>  W_t @ q = W_0 @ q - (eta * gamma_vis / D) * <k, q> * err
        eta = 0.08
        kq_dot = jnp.sum(k * q, axis=-1, keepdims=True) / float(TTT_FAST_DIM)
        w0_q = self.ttt_w0(q)
        wt_q = w0_q - (eta * gamma_vis) * kq_dot * err
        m_ttt = nnx.swish(wt_q) + gamma_phase * nnx.swish(self.ttt_phase_proj(h))

        combined = jnp.concatenate([h, m_ttt], axis=-1)
        return self.ttt_out_adarms(combined) * is_pick

    @override
    def embed_prefix(self, obs: _model.Observation):
        tokens, input_mask, ar_mask = super().embed_prefix(obs)
        if self.use_rel_prefix:
            feat, is_pick, _, _ = self._build_rel_features(obs)
            h_p = nnx.swish(self.rel_prefix_in(feat))
            rel_tokens = self.rel_prefix_out(h_p).reshape(feat.shape[0], 2, tokens.shape[-1])
            rel_tokens = (rel_tokens * is_pick[:, None, :]).astype(tokens.dtype)
            tokens = jnp.concatenate([tokens, rel_tokens], axis=1)
            rel_mask = jnp.ones((feat.shape[0], 2), dtype=jnp.bool_)
            input_mask = jnp.concatenate([input_mask, rel_mask], axis=1)
            ar_mask = jnp.concatenate([ar_mask, jnp.array([False, False], dtype=jnp.bool_)], axis=0)
        return tokens, input_mask, ar_mask

    @override
    def embed_suffix(self, obs, noisy_actions, timestep):
        tokens, input_mask, ar_mask, adarms_cond = super().embed_suffix(obs, noisy_actions, timestep)
        if self.use_physttt and adarms_cond is not None:
            ttt_res = self._physttt_adarms_residual(obs).astype(adarms_cond.dtype)
            adarms_cond = adarms_cond + ttt_res
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(self, rng, observation, actions, *, train: bool = False):
        if not self.use_ph_fm:
            return super().compute_loss(rng, observation, actions, train=train)

        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        phys_mask = (jnp.arange(self.action_dim) < PHYSICAL_DIM).astype(actions.dtype)
        noise = noise * phys_mask
        x_t = (time_expanded * noise + (1.0 - time_expanded) * actions) * phys_mask
        u_t = (noise - actions) * phys_mask

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        v_phys = v_t[..., :PHYSICAL_DIM]
        u_phys = u_t[..., :PHYSICAL_DIM]
        dim_w = jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, self.gripper_weight], dtype=jnp.float32)
        dim_w = dim_w / jnp.mean(dim_w)
        h_w = jnp.exp(-self.horizon_decay * jnp.arange(self.action_horizon, dtype=jnp.float32))
        h_w = h_w / jnp.mean(h_w)

        pos_err = jnp.mean(jnp.square(v_phys - u_phys) * dim_w[None, None, :], axis=-1)
        if self.velocity_weight > 0.0 and self.action_horizon > 1:
            dv = v_phys[:, 1:, :] - v_phys[:, :-1, :]
            du = u_phys[:, 1:, :] - u_phys[:, :-1, :]
            vel_err = jnp.mean(jnp.square(dv - du) * dim_w[None, None, :], axis=-1)
            vel_pad = jnp.pad(vel_err, ((0, 0), (0, 1)))
            total = (pos_err + self.velocity_weight * vel_pad) * h_w[None, :]
        else:
            total = pos_err * h_w[None, :]
        return total

    @override
    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        if not self.use_ph_fm:
            return super().sample_actions(rng, observation, num_steps=num_steps, noise=noise)
        import einops
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        phys_mask = (jnp.arange(self.action_dim) < PHYSICAL_DIM).astype(jnp.float32)
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
        noise = noise * phys_mask

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            x_t = x_t * phys_mask
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_s = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask_s, suffix_attn_mask], axis=-1)
            pos = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=pos,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :]) * phys_mask
            return (x_t + dt * v_t) * phys_mask, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0 * phys_mask

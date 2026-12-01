"""Geo-PH-pi0.5: 3D Perceived-Anchor Spatio-Temporal AdaRMS + Physical-Horizon Flow Matching."""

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
GEO_STATE_DIM = 13  # 8 proprio + 3 anchor_xyz + 1 radius + 1 is_pick
FOURIER_BANDS = 4   # 4 bands * 2 (sin/cos) * 3 coords = 24 dims -> total 37 dims
GEO_INPUT_DIM = GEO_STATE_DIM + 2 * 3 * FOURIER_BANDS


def encode_geo_state(
    state_norm_8: np.ndarray,
    center_m: np.ndarray | list[float] | None,
    radius_m: float | None,
    skill: str,
    geo_stats: dict,
    *,
    rng: np.random.Generator | None = None,
    center_jitter_m: float = 0.0,
    radius_jitter_m: float = 0.0,
) -> np.ndarray:
    """Single source of truth for 32-dim observation state packing (training & inference)."""
    out = np.zeros((32,), dtype=np.float32)
    out[:PHYSICAL_DIM] = np.asarray(state_norm_8, dtype=np.float32)
    if skill == 'S' and center_m is not None:
        c = np.asarray(center_m, dtype=np.float32).copy()
        r = float(radius_m if radius_m is not None else geo_stats['radius_mean'])
        if rng is not None and center_jitter_m > 0.0:
            c = c + rng.normal(0.0, center_jitter_m, size=(3,)).astype(np.float32)
        if rng is not None and radius_jitter_m > 0.0:
            r = float(np.clip(r + rng.normal(0.0, radius_jitter_m), 0.015, 0.060))
        c_mean = np.asarray(geo_stats['center_mean'], dtype=np.float32)
        c_std = np.asarray(geo_stats['center_std'], dtype=np.float32)
        out[8:11] = np.clip((c - c_mean) / c_std, -3.5, 3.5)
        out[11] = float(np.clip((r - float(geo_stats['radius_mean'])) / float(geo_stats['radius_std']), -3.5, 3.5))
        out[12] = 1.0
    return out


@dataclasses.dataclass(frozen=True)
class GeoPHPi0Config(pi0_config.Pi0Config):
    use_geo_adarms: bool = True
    use_ph_fm: bool = True
    gripper_weight: float = 2.0
    horizon_decay: float = 0.12
    velocity_weight: float = 0.15

    @override
    def create(self, rng: jax.Array) -> 'GeoPHPi0':
        return GeoPHPi0(self, rngs=nnx.Rngs(rng))


class GeoPHPi0(_pi0.Pi0):
    """OpenPI pi0.5 extended with zero-initialized Spatio-Temporal GeoAdaRMS and PH-FM Loss."""

    def __init__(self, config: GeoPHPi0Config, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)
        self.use_geo_adarms = bool(config.use_geo_adarms)
        self.use_ph_fm = bool(config.use_ph_fm)
        self.gripper_weight = float(config.gripper_weight)
        self.horizon_decay = float(config.horizon_decay)
        self.velocity_weight = float(config.velocity_weight)
        if self.use_geo_adarms:
            width = self.action_in_proj.out_features
            self.geo_mlp_in = nnx.Linear(GEO_INPUT_DIM, width, rngs=rngs)
            # Zero-initialized output ensures exact identity with pi05_base at step 0.
            self.geo_mlp_out = nnx.Linear(
                width,
                width,
                kernel_init=nnx.initializers.zeros_init(),
                bias_init=nnx.initializers.zeros_init(),
                rngs=rngs,
            )

    def _geo_adarms_residual(self, obs: _model.Observation) -> jax.Array:
        state = obs.state[:, :GEO_STATE_DIM].astype(jnp.float32)
        c_norm = state[:, 8:11]
        is_pick = state[:, 12:13]
        freqs = (2.0 ** jnp.arange(FOURIER_BANDS, dtype=jnp.float32)) * jnp.pi
        angles = c_norm[:, :, None] * freqs[None, None, :]  # (b, 3, F)
        fourier = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1).reshape(state.shape[0], -1)
        fourier = fourier * is_pick
        feat = jnp.concatenate([state, fourier], axis=-1)
        h = nnx.swish(self.geo_mlp_in(feat))
        return self.geo_mlp_out(h) * is_pick

    @override
    def embed_suffix(self, obs, noisy_actions, timestep):
        tokens, input_mask, ar_mask, adarms_cond = super().embed_suffix(obs, noisy_actions, timestep)
        if self.use_geo_adarms and adarms_cond is not None:
            geo_res = self._geo_adarms_residual(obs).astype(adarms_cond.dtype)
            adarms_cond = adarms_cond + geo_res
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
        # R1-M2 fix: zero-mask padded action dims (8..31) in x_t during BOTH training and ODE denoising
        # so unconstrained padded velocity heads never corrupt action_in_proj during sampling.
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

        # Physical-dim masked + gripper-weighted + horizon-decayed + velocity-consistent loss.
        v_phys = v_t[..., :PHYSICAL_DIM]
        u_phys = u_t[..., :PHYSICAL_DIM]
        dim_w = jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, self.gripper_weight], dtype=jnp.float32)
        dim_w = dim_w / jnp.mean(dim_w)
        h_w = jnp.exp(-self.horizon_decay * jnp.arange(self.action_horizon, dtype=jnp.float32))
        h_w = h_w / jnp.mean(h_w)

        pos_err = jnp.mean(jnp.square(v_phys - u_phys) * dim_w[None, None, :], axis=-1)  # (b, H)
        if self.velocity_weight > 0.0 and self.action_horizon > 1:
            dv = v_phys[:, 1:, :] - v_phys[:, :-1, :]
            du = u_phys[:, 1:, :] - u_phys[:, :-1, :]
            vel_err = jnp.mean(jnp.square(dv - du) * dim_w[None, None, :], axis=-1)  # (b, H-1)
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

"""Inference-only fast-weight interventions; training sources and parameters stay unchanged."""
import jax
import jax.numpy as jnp
from flax import nnx


def shuffled_weight(weight, donor, has_donor):
    # The donor is the most recent *other* session; first-session fallback is deterministic.
    source = jnp.where(has_donor, donor, weight)
    return jnp.roll(jnp.roll(source, 1, axis=-2), 7, axis=-1)


def install(module, mode, *, eta_zero=False, force_write=False, shuffle_w=False):
    if mode in ('seq_physttt_v2', 'seq_physttt_v3'):
        class RuntimeMemory(module.SeqMemory):
            def recurrence(self, w, k, v, gamma):
                if eta_zero:
                    return w
                return super().recurrence(w, k, v, gamma)

            def cell(self, w, inputs):
                if force_write:
                    state, proprio, visual, observed, override = inputs
                    inputs = state, proprio, visual, jnp.ones_like(observed), jnp.ones_like(override)
                return super().cell(w, inputs)

            def scan(self, sequence, *, gate_override=None):
                w, memory, checks, trace = super().scan(sequence, gate_override=gate_override)
                checks['delta_w_norm'] = jnp.linalg.norm(w - trace['weights'][:, -2], axis=(-2, -1))
                if shuffle_w:
                    w = shuffled_weight(w, self.cf_donor.value, self.cf_has_donor.value)
                    memory = nnx.swish(jnp.einsum('bij,bj->bi', w, self.pq(sequence['proprio'][:, -1])))
                    checks.update(self.check(memory, sequence['proprio'][:, -1],
                                             sequence['visual'][:, -1], sequence['state'][:, -1]))
                    checks['delta_w_norm'] = jnp.linalg.norm(w - trace['weights'][:, -2], axis=(-2, -1))
                checks['_fast_weights'] = w
                return w, memory, checks, trace
        module.SeqMemory = RuntimeMemory
    elif mode == 'physttt':
        class RuntimePhysTTT(module.PhysTTTPi0):
            def fast_weight_read(self, obs):
                feat, pick, gamma, phase = self._build_rel_features(obs)
                if force_write:
                    gamma = jnp.ones_like(gamma)
                h = nnx.swish(self.rel_enc(feat))
                q, k, v = self.ttt_q(h), self.ttt_k(h), self.ttt_v(h)
                err = self.ttt_w0(k) - jax.lax.stop_gradient(v)
                # nnx.Linear stores [input, output]; use column-vector W throughout.
                w0 = jnp.broadcast_to(self.ttt_w0.kernel.value.T, (q.shape[0], q.shape[-1], q.shape[-1]))
                eta = 0. if eta_zero else .08
                w = w0 - eta * gamma[:, :, None] * err[:, :, None] * k[:, None, :] / q.shape[-1]
                if shuffle_w:
                    w = shuffled_weight(w, self.cf_donor.value, self.cf_has_donor.value)
                if shuffle_w:
                    read = jnp.einsum('bij,bj->bi', w, q) + self.ttt_w0.bias.value
                else:
                    # Preserve A5's exact arithmetic when content is not substituted.
                    kq_dot = jnp.sum(k * q, axis=-1, keepdims=True) / float(module.TTT_FAST_DIM)
                    read = self.ttt_w0(q) - (eta * gamma) * kq_dot * err
                memory = nnx.swish(read) + phase * nnx.swish(self.ttt_phase_proj(h))
                checks = dict(gamma_vis=gamma[:, 0], p_phase=phase[:, 0],
                              delta_w_norm=jnp.linalg.norm(w - w0, axis=(-2, -1)), _fast_weights=w)
                return self.ttt_out_adarms(jnp.concatenate([h, memory], -1)) * pick, checks

            def _physttt_adarms_residual(self, obs):
                return self.fast_weight_read(obs)[0]
        module.PhysTTTPi0 = RuntimePhysTTT

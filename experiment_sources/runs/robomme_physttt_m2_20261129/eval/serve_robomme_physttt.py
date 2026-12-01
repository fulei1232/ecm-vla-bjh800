#!/usr/bin/env python3
"""M2 EMA policy, official WebSocket protocol, full-episode compact features.

Run through eval_env.sh. W is reconstructed from w0 over each causal L=8
window, exactly as training; W is NOT carried between action chunks.
"""
import argparse
import asyncio
import dataclasses
import json
import logging
import signal
from pathlib import Path

import numpy as np
from flax import nnx
import jax
import jax.numpy as jnp
from openpi import transforms
from openpi.models import model as api, gemma
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.shared import array_typing, normalize as official_norm
from openpi.serving.websocket_policy_server import WebsocketPolicyServer, _health_check
import websockets.asyncio.server as ws_server

from eval_common import ROOT, SEED, sha256
from robomme_data import DATA, causal_indices, normalize
from robomme_physttt_pi0 import GeneralSeqPhysTTT, GeneralSeqPhysTTTConfig, SeqMemory, pooled_rgb, unit


class EpisodeHistory:
    def __init__(self, stats):
        self.stats = stats
        self._pool = jax.jit(pooled_rgb)
        self.reset()

    def reset(self):
        self.states, self.deltas, self.times, self.visual, self.occluded = [], [], [], [], []
        self.raw_state = self.current_rgb = None

    def __len__(self):
        return len(self.states)

    def append(self, front, wrist, state, *, occluded=False):
        rgb = np.stack([front, wrist])
        state = np.asarray(state, np.float32)
        if rgb.shape != (2,256,256,3) or rgb.dtype != np.uint8:
            raise ValueError("History requires uint8 HWC RGB 256x256 from both cameras")
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("History requires finite 8D joint/gripper state")
        norm = normalize(state, self.stats["state"])
        delta = norm - (self.states[-1] if self.states else norm)
        t = np.float32(min(len(self)/1300., 1.))
        visual = np.asarray(self._pool(rgb[None,None]))[0,0].copy()
        self.states.append(norm)
        self.deltas.append(delta)
        self.times.append(t)
        self.visual.append(visual)
        self.occluded.append(bool(occluded))
        self.raw_state, self.current_rgb = state.copy(), rgb.copy()

    def window(self):
        if not len(self):
            raise ValueError("Empty episode; upload initial observations including demo")
        idx = causal_indices(len(self)-1)
        proprio = np.c_[np.asarray(self.states)[idx], np.asarray(self.deltas)[idx],
                        np.asarray(self.times)[idx]].astype(np.float32)
        return {"proprio": proprio[None], "visual": np.asarray(self.visual)[idx][None]}, idx

    def feature(self, index):
        return np.r_[self.states[index], self.deltas[index], self.times[index], self.visual[index]].astype(np.float32)


class CachedSeqMemory(SeqMemory):
    def features(self, sequence):
        if "visual" not in sequence:
            return super().features(sequence)
        assert sequence["proprio"].shape[1:] == (8,17)
        assert sequence["visual"].shape[1:] == (8,192)
        return jnp.concatenate([sequence["proprio"], sequence["visual"]], -1)

    def scan(self, sequence, *, gate_override=None, offsets=None, temporal_grad_mask=None):
        if self.cf_force_write:
            gate_override = jnp.ones(sequence["proprio"].shape[:2], jnp.float32)
        ad, prefix, trace = super().scan(sequence, gate_override=gate_override,
                                       offsets=offsets, temporal_grad_mask=temporal_grad_mask)
        prior = jnp.broadcast_to(self.w0.value, trace["weights"][:,0].shape)
        final = trace["weights"][:,-1]
        if self.cf_eta_zero:
            final = prior
            trace["weights"] = jnp.broadcast_to(prior[:,None], trace["weights"].shape)
        if self.cf_shuffle_w:
            # Fixed seeded row permutation breaks learned key/value association.
            order = jax.random.permutation(jax.random.key(SEED), 64)
            final = final[:,order,:]
        if self.cf_eta_zero or self.cf_shuffle_w:
            feat = self.features(sequence)
            memory = nnx.swish(jnp.einsum("bij,bj->bi", final, unit(self.pq(feat[:,-1]))))
            current = nnx.swish(self.current(feat[:,-1]))
            pair = jnp.concatenate([current,memory], -1)
            ad = self.out_adarms(pair)
            prefix = self.out_prefix(pair).reshape(-1,2,self.prefix_width)
            trace["memory"] = memory
        trace["read_weight"] = final
        return ad, prefix, trace


class OnlineModel(GeneralSeqPhysTTT):
    def __init__(self, config, rngs, *, cf_eta_zero=False, cf_force_write=False, cf_shuffle_w=False):
        super().__init__(config, rngs)
        if self.mode != "vanilla":
            self.seq = CachedSeqMemory(self.action_in_proj.out_features,
                                       gemma.get_config(config.paligemma_variant).width,
                                       rngs=rngs, disable_vis_gate=config.disable_vis_gate)
            self.seq.cf_eta_zero = cf_eta_zero
            self.seq.cf_force_write = cf_force_write
            self.seq.cf_shuffle_w = cf_shuffle_w


def load_checkpoint(checkpoint, mode, **counterfactuals):
    checkpoint = Path(checkpoint).resolve()
    marker = json.loads((checkpoint/"_CHECKPOINT_METADATA").read_text())
    if not marker.get("commit_timestamp_nsecs") or not (checkpoint/"params/_METADATA").is_file():
        raise ValueError("Checkpoint has not committed")
    saved_config = json.loads((checkpoint.parent.parent/"config.json").read_text())
    config = GeneralSeqPhysTTTConfig(**{**saved_config["model"], "mode": "vanilla" if mode == "vanilla" else "seq",
                                        "disable_vis_gate": mode == "nogate"})
    abstract = nnx.eval_shape(lambda: OnlineModel(config, nnx.Rngs(SEED), **counterfactuals))
    graph, expected = nnx.split(abstract, nnx.Param)
    loaded = api.restore_params(checkpoint/"params", restore_type=np.ndarray)
    if mode == "vanilla":
        loaded.pop("seq", None)
    reference = expected.to_pure_dict()
    array_typing.check_pytree_equality(expected=reference, got=loaded, check_shapes=True, check_dtypes=False)
    expected.replace_by_pure_dict(jax.tree.map(lambda shape,x: jnp.asarray(x,dtype=shape.dtype), reference,loaded))
    model = nnx.merge(graph, expected)
    model.eval()
    return model, saved_config


class M2Policy:
    def __init__(self, model, stats=None, num_steps=10):
        self.model = model
        self.stats = stats or json.loads((DATA/"meta/norm_stats.json").read_text())["norm_stats"]
        self.history = EpisodeHistory(self.stats)
        self.tokenizer = PaligemmaTokenizer(200)
        self._unnormalize = transforms.Unnormalize({"actions":official_norm.load(DATA/"meta")["actions"]}, use_quantiles=True)
        self._absolute = transforms.AbsoluteActions(transforms.make_bool_mask(7,-1))
        self._resize = transforms.ResizeImages(224,224)
        self.num_steps = num_steps

        def forward(rng, observation, sequence):
            actions = model.sample_actions(rng, observation, sequence=sequence, num_steps=num_steps)
            if model.mode == "vanilla":
                gamma = jnp.ones((1,8))
                delta = jnp.float32(0)
            else:
                _, _, trace = model.seq.scan(sequence)
                gamma = trace["gamma_vis"]
                delta = jnp.linalg.norm(trace["read_weight"] - model.seq.w0.value[None])
            return actions, gamma, delta
        self._forward = jax.jit(forward)

        def gates(features):
            if model.mode == "vanilla" or model.seq.disable_vis_gate or model.seq.cf_force_write:
                return jnp.ones(features.shape[:2])
            logits = model.seq.encode_writes(features)[2]
            prob = jax.nn.sigmoid(logits)
            return jnp.where(prob < .5, 0., prob)
        self._gates = jax.jit(gates)
        self.reset()

    def reset(self):
        self.history.reset()
        self.rng = jax.random.key(SEED)
        self.requests = 0
        self.exec_start = None
        return {"reset_finished": True, "history_length": 0}

    def observation(self, prompt):
        if not len(self.history):
            raise ValueError("Initial history missing")
        images = self._resize({"image": dict(zip(("base_0_rgb","left_wrist_0_rgb"),
                                                  self.history.current_rgb))})["image"]
        tokens, mask = self.tokenizer.tokenize(prompt.lower(), state=None)
        state = np.zeros((1,32),np.float32)
        state[0,:8] = self.history.states[-1]
        return api.Observation.from_dict(dict(image={k:v[None] for k,v in images.items()},
            image_mask={k:np.ones(1,bool) for k in images}, state=state,
            tokenized_prompt=tokens[None].astype(np.int32), tokenized_prompt_mask=mask[None].astype(bool)))

    def denormalize_actions(self, normalized):
        actions = np.asarray(normalized)[...,:8].copy()
        data = self._unnormalize({"actions":actions})
        return self._absolute({**data, "state":self.history.raw_state.copy()})["actions"]

    def infer(self, request):
        if request.get("reset", False):
            return self.reset()
        if request.get("add_buffer", False):
            start = int(request["frame_start"])
            if start != len(self.history):
                raise ValueError(f"Duplicate/gapped history: frame_start={start}, expected={len(self.history)}")
            images, wrist = np.asarray(request["images"]), np.asarray(request["wrist_images"])
            states = np.asarray(request["state"])
            if images.ndim == 5 and images.shape[1] == 1:
                images = images[:,0]
            if wrist.ndim == 5 and wrist.shape[1] == 1:
                wrist = wrist[:,0]
            if len(images) != len(wrist) or len(images) != len(states) or not len(images):
                raise ValueError("Unequal/empty double-camera buffer")
            flags = request.get("occluded", [False]*len(images))
            if len(flags) != len(images):
                raise ValueError("Occlusion flags length mismatch")
            if start == 0:
                self.exec_start = int(request["exec_start_idx"])
                if not 0 <= self.exec_start < len(images):
                    raise ValueError("Invalid initial demo/execution boundary")
            records = []
            for front, hand, state, flag in zip(images,wrist,states,flags,strict=True):
                self.history.append(front,hand,state,occluded=flag)
                index = len(self.history)-1
                gamma = float(self._gates(self.history.feature(index)[None,None])[0,0])
                records.append({"frame":index, "execution_step":index-self.exec_start,
                                "occluded":bool(flag), "gamma_vis":gamma, "frozen":gamma == 0})
            return {"add_buffer_finished": True, "history_length":len(self.history), "frame_diagnostics":records}
        if not len(self.history):
            raise ValueError("Inference before history/reset")
        if not np.array_equal(np.asarray(request["observation/state"],np.float32), self.history.raw_state):
            raise ValueError("Current state differs from uploaded history")
        for key, image in zip(("observation/image","observation/wrist_image"), self.history.current_rgb):
            if not np.array_equal(request[key], image):
                raise ValueError("Current camera differs from uploaded history")
        observation = self.observation(request["prompt"])
        sequence, indices = self.history.window()
        self.rng, sample_rng = jax.random.split(self.rng)
        actions, gamma, delta = self._forward(sample_rng, observation, sequence)
        actions = self.denormalize_actions(np.asarray(actions)[0])
        gamma, delta = np.asarray(gamma)[0], float(delta)
        if actions.shape != (20,8) or not np.isfinite(actions).all() or not np.isfinite(gamma).all() or not np.isfinite(delta):
            raise FloatingPointError("Invalid model output")
        self.requests += 1
        return {"actions":actions, "gamma_vis_last":float(gamma[-1]), "gamma_vis_mean":float(gamma.mean()),
                "freeze_fraction":float((gamma == 0).mean()), "delta_w_norm":delta,
                "gamma_vis":gamma, "history_indices":indices, "history_length":len(self.history)}


class GracefulServer(WebsocketPolicyServer):
    async def run(self):
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        async with ws_server.serve(self._handler, self._host, self._port, compression=None,
                                   max_size=None, process_request=_health_check, close_timeout=10):
            await stop.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("physttt","nogate","vanilla"), default="physttt")
    parser.add_argument("--port", type=int, default=28671)
    parser.add_argument("--cf-eta-zero", action="store_true")
    parser.add_argument("--cf-force-write", action="store_true")
    parser.add_argument("--cf-shuffle-w", action="store_true")
    args = parser.parse_args()
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("Production serving requires exactly the released policy GPU")
    cf = {name:getattr(args,name) for name in ("cf_eta_zero","cf_force_write","cf_shuffle_w")}
    model, config = load_checkpoint(args.checkpoint,args.mode,**cf)
    policy = M2Policy(model)
    metadata = {"model_seed":SEED, "checkpoint":str(args.checkpoint.resolve()), "mode":args.mode,
                "action_horizon":20, "execution_horizon":16, "history_length":8, **cf,
                "training_run":config["run"], "source_sha256":config["source_sha256"],
                "server_sha256":sha256(__file__)}
    logging.basicConfig(level=logging.INFO, force=True)
    print("MODEL_LOADED "+json.dumps(metadata), flush=True)
    GracefulServer(policy,host="127.0.0.1",port=args.port,metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CPU-only acceptance tests against real HDF5 and the actual small Pi0 network."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# Keep test CPU work low priority and limited while the full training runs.
if hasattr(os,"sched_getaffinity"):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-2:])
try:
    os.nice(10)
except PermissionError:
    pass
import ast
import dataclasses
import gc
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import h5py
import numpy as np
from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
from openpi import transforms
from openpi.models import pi0, siglip
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.shared import normalize as official_norm

from eval_common import ROOT,EVAL,POLICY,SIM,SIM_PY,TASKS,CATEGORIES,BurstOcclusion,atomic_json,sha256
from robomme_data import DATA,RoboMMEBatches,causal_indices,normalize
from robomme_physttt_pi0 import GeneralSeqPhysTTTConfig,pooled_rgb
from serve_robomme_physttt import EpisodeHistory,M2Policy,OnlineModel,load_checkpoint,GracefulServer

REPORT = {}
def passed(name,details=True):
    REPORT[name] = details
    print("PASS "+name+" "+json.dumps(details),flush=True)

def preprocessing_policy(stats):
    p = M2Policy.__new__(M2Policy)
    p.stats = stats
    p.history = EpisodeHistory(stats)
    p.tokenizer = PaligemmaTokenizer(200)
    p._resize = transforms.ResizeImages(224,224)
    p._unnormalize = transforms.Unnormalize({"actions":official_norm.load(DATA/"meta")["actions"]},use_quantiles=True)
    p._absolute = transforms.AbsoluteActions(transforms.make_bool_mask(7,-1))
    return p

def test_parity():
    records = json.loads((ROOT/"audit/dataset.json").read_text())["records"]
    selected = [min((r for r in records if r["task"]==task),key=lambda r:r["length"])
                for task in ("VideoUnmask","BinFill")]
    assert selected[0]["exec_start"]>0 and selected[1]["exec_start"]==0
    ds = RoboMMEBatches.__new__(RoboMMEBatches)
    ds.records = selected
    ds.stats = json.loads((DATA/"meta/norm_stats.json").read_text())["norm_stats"]
    ds.files = {r["task"]:h5py.File(r["h5"],"r") for r in selected}
    ds.pool = ThreadPoolExecutor(max_workers=1)
    ds.motion,ds.normalized,ds.prompts = [],[],[]
    tokenizer = PaligemmaTokenizer(200)
    for r in selected:
        group = ds.files[r["task"]][r["episode"]]
        state,action = [],[]
        for t in range(r["length"]):
            ts = group[f"timestep_{t}"]
            state.append(np.r_[ts["obs/joint_state"][()],ts["obs/gripper_state"][()][:1]])
            action.append(ts["action/joint_action"][()])
            assert bool(ts["info/is_video_demo"][()]) == (t<r["exec_start"])
        motion = dict(state=np.asarray(state,np.float32),action=np.asarray(action,np.float32))
        ds.motion.append(motion)
        ds.normalized.append(normalize(motion["state"],ds.stats["state"]))
        real_prompt = group["setup/task_goal"][()][0].decode().lower()
        assert real_prompt == r["prompt"]
        ds.prompts.append(tokenizer.tokenize(real_prompt,state=None))
    pool_reference = jax.jit(pooled_rgb)
    summary = []
    fixture = None
    try:
        for i,r in enumerate(selected):
            policy = preprocessing_policy(ds.stats)
            maxima = dict(state=0.,delta_state=0.,t_norm=0.,visual=0.,current_rgb=0.,action_denorm=0.)
            for t in range(r["length"]):
                ts = ds.files[r["task"]][r["episode"]][f"timestep_{t}"]
                front,wrist = ts["obs/front_rgb"][()],ts["obs/wrist_rgb"][()]
                policy.history.append(front,wrist,ds.motion[i]["state"][t])
                online,idx = policy.history.window()
                np.testing.assert_array_equal(idx,causal_indices(t))
                if t >= r["exec_start"]:
                    # Call the unchanged training batch method, not a copied formula.
                    obs,actions,sequence,_ = ds.batch(0,1,7,p_occ=0,pairs=[(i,t)])
                    rgb,proprio = sequence["rgb"],sequence["proprio"]
                    online_obs = policy.observation(r["prompt"].upper())
                    for key in obs.images:
                        maxima["current_rgb"] = max(maxima["current_rgb"],float(np.max(np.abs(obs.images[key]-online_obs.images[key]))))
                        np.testing.assert_array_equal(obs.images[key],online_obs.images[key])
                    for key in ("state","tokenized_prompt","tokenized_prompt_mask"):
                        np.testing.assert_array_equal(getattr(obs,key),getattr(online_obs,key))
                    official = transforms.Unnormalize({"actions":official_norm.load(DATA/"meta")["actions"]},use_quantiles=True)(
                        {"actions":actions[0,:,:8].copy()})
                    official = transforms.AbsoluteActions(transforms.make_bool_mask(7,-1))(
                        {**official,"state":ds.motion[i]["state"][t].copy()})["actions"]
                    actual = policy.denormalize_actions(actions[0])
                    np.testing.assert_array_equal(actual,official)
                    maxima["action_denorm"] = max(maxima["action_denorm"],float(np.max(np.abs(actual-official))))
                    raw = ds.motion[i]["action"][np.minimum(t+np.arange(20),r["length"]-1)]
                    np.testing.assert_allclose(actual,raw,rtol=0,atol=5e-6)
                    if fixture is None and i==0:
                        fixture = (front.copy(),wrist.copy(),ds.motion[i]["state"][t].copy(),r["prompt"])
                else:
                    # Demo frames are not supervised samples, but use the same offline window extractor.
                    rgb = ds.read_window((i,t))[None]
                    norm = ds.normalized[i]
                    proprio = np.c_[norm[idx],norm[idx]-norm[np.maximum(idx-1,0)],
                                    np.minimum(idx/1300.,1.).astype(np.float32)][None]
                for name,sl in (("state",slice(0,8)),("delta_state",slice(8,16)),("t_norm",slice(16,17))):
                    error = float(np.max(np.abs(online["proprio"][...,sl]-proprio[...,sl])))
                    maxima[name] = max(maxima[name],error)
                    assert error < 1e-5,(r["task"],t,name,error)
                expected_visual = np.asarray(pool_reference(rgb))
                error = float(np.max(np.abs(online["visual"]-expected_visual)))
                maxima["visual"] = max(maxima["visual"],error)
                assert error < 1e-5,(r["task"],t,"visual",error)
            assert len(policy.history)==r["length"]
            summary.append(dict(task=r["task"],episode=r["episode"],frames=r["length"],
                                demo_frames=r["exec_start"],max_error=maxima,all_prompt_tokens_equal=True,
                                all_action_denormalization_equal=True))
            passed("real_hdf5_"+r["task"],summary[-1])
            policy.history.reset()
            assert len(policy.history)==0 and policy.history.raw_state is None and policy.history.current_rgb is None
        passed("training_online_parity",{"max_error":max(v for row in summary for v in row["max_error"].values()),
                                        "trajectories":summary})
        return fixture
    finally:
        ds.close()

def test_occlusion():
    digest = hashlib.sha256()
    runs = []
    for task in TASKS:
        for episode in range(20):
            a,b = BurstOcclusion(task,episode,"burst",.30),BurstOcclusion(task,episode,"burst",.30)
            assert a.schedule==b.schedule and a.digest==b.digest
            digest.update(a.digest.encode())
            start = None
            for t in range(1302):
                ma,mb = a.mask(t),b.mask(t)
                np.testing.assert_array_equal(ma,mb)
                if ma.any():
                    assert ma.sum()>=160*160
                    if start is None: start=t
                elif start is not None:
                    assert 2<=t-start<=4
                    runs.append(t-start); start=None
            assert not a.mask(-1).any()
            clean = BurstOcclusion(task,episode,"none")
            assert all(x is None for x in clean.schedule)
    image = np.full((256,256,3),211,np.uint8)
    a = BurstOcclusion("BinFill",0,"burst",.30)
    t = next(t for t,rect in enumerate(a.schedule) if rect is not None)
    x,y,flag = a.apply(image,image,t)
    assert flag and np.all(image==211)
    np.testing.assert_array_equal(x,y)
    assert set(runs)=={2,3,4}
    passed("paired_pixel_exact_occlusion",dict(episodes=120,frames_per_episode=1302,
           cohort_schedule_sha256=digest.hexdigest(),burst_lengths=sorted(set(runs)),
           demo_unchanged=True,physical_state_untouched=True))

def test_model(fixture):
    import orbax.checkpoint as ocp
    front,wrist,state,prompt = fixture
    config = GeneralSeqPhysTTTConfig(paligemma_variant="dummy",action_expert_variant="dummy",dtype="float32")
    original_siglip = siglip.Module
    def small_siglip(**kwargs):
        return original_siglip(**{**kwargs,"variant":"mu/14"})
    # Actual official SigLIP + Gemma + Pi0, only their width/depth are reduced.
    with patch.object(pi0._siglip,"Module",small_siglip):
        model = OnlineModel(config,nnx.Rngs(7))
        for i,name in enumerate(("out_adarms","out_prefix")):
            layer = getattr(model.seq,name)
            layer.kernel.value = jax.random.normal(jax.random.key(20+i),layer.kernel.value.shape)*.02
        # Untrained adaRMS kernels are zero: activate these test weights so
        # counterfactual memory changes must propagate through the actual action head.
        model_state = nnx.state(model,nnx.Param)
        flat = traverse_util.flatten_dict(model_state.to_pure_dict())
        changed = 0
        for key,value in flat.items():
            if key[-1]=="kernel" and "norm" in "/".join(key) and np.all(np.asarray(value)==0):
                flat[key] = jax.random.normal(jax.random.key(100+changed),value.shape)*.02
                changed += 1
        assert changed>0
        model_state.replace_by_pure_dict(traverse_util.unflatten_dict(flat))
        nnx.update(model,model_state)
        model.seq.write_gate.kernel.value = jnp.zeros_like(model.seq.write_gate.kernel.value)
        model.seq.write_gate.bias.value = jnp.array([1.],jnp.float32)
        model.eval()
        directory = EVAL/"tests"/f"tiny_{socket.gethostname()}_{time.time_ns()}"
        atomic_json(directory/"config.json",{"model":dataclasses.asdict(config),"run":"cpu_test",
                                            "source_sha256":{}})
        params = nnx.state(model,nnx.Param).to_pure_dict()
        with ocp.CheckpointManager(directory/"checkpoints",
             options=ocp.CheckpointManagerOptions(enable_async_checkpointing=False)) as manager:
            manager.save(1,args=ocp.args.Composite(params=ocp.args.StandardSave({"params":params})))
            manager.wait_until_finished()
        restored,_ = load_checkpoint(directory/"checkpoints/1","physttt")
        for a,b in zip(jax.tree.leaves(params),jax.tree.leaves(nnx.state(restored,nnx.Param).to_pure_dict()),strict=True):
            np.testing.assert_array_equal(a,b)
        passed("actual_checkpoint_restore",{"max_error":0.0,"reduced_network":True})
        reference = config.create(jax.random.key(7))
        nnx.update(reference,nnx.state(restored,nnx.Param))
        reference.eval()

        upload = {"add_buffer":True,"images":np.stack([front]*5),"wrist_images":np.stack([wrist]*5),
                  "state":np.stack([state]*5),"frame_start":0,"exec_start_idx":3,"occluded":[False]*5}
        request = {"observation/image":front,"observation/wrist_image":wrist,
                   "observation/state":state,"prompt":prompt}
        cases = {}
        base_actions = None
        for label in ("physttt","eta_zero","force_write","shuffle_w","nogate","vanilla"):
            restored.mode = "vanilla" if label=="vanilla" else "seq"
            restored.seq.cf_eta_zero = label=="eta_zero"
            restored.seq.cf_force_write = label=="force_write"
            restored.seq.cf_shuffle_w = label=="shuffle_w"
            restored.seq.disable_vis_gate = label=="nogate"
            policy = M2Policy(restored,num_steps=1)
            response = policy.infer(upload)
            assert response["history_length"]==5 and len(response["frame_diagnostics"])==5
            out = policy.infer(request)
            assert out["actions"].shape==(20,8) and np.isfinite(out["actions"]).all()
            for name in ("gamma_vis_last","gamma_vis_mean","freeze_fraction","delta_w_norm"):
                assert np.isfinite(out[name])
            if label=="physttt":
                sequence = {"rgb":np.broadcast_to(np.stack([front,wrist]),(1,8,2,256,256,3)).copy(),
                            "proprio":policy.history.window()[0]["proprio"]}
                key = jax.random.split(jax.random.key(7))[1]
                expected = jax.jit(lambda k,o,s: reference.sample_actions(k,o,sequence=s,num_steps=1))(
                    key,policy.observation(prompt),sequence)
                expected = policy.denormalize_actions(np.asarray(expected)[0])
                diff = float(np.max(np.abs(expected-out["actions"])))
                assert diff < 1e-5,diff
                base_actions = out["actions"]
                cases["uncached_source_forward_max_error"] = diff
                assert out["delta_w_norm"]>0
            if label=="eta_zero":
                assert out["delta_w_norm"]==0
            if label in ("force_write","nogate","vanilla"):
                assert out["gamma_vis_last"]==1 and out["freeze_fraction"]==0
            if label in ("eta_zero","shuffle_w"):
                assert not np.array_equal(out["actions"],base_actions),label
            original = out["actions"].copy()
            assert policy.infer({"reset":True})["history_length"]==0
            assert len(policy.history)==0 and policy.requests==0 and policy.exec_start is None
            assert policy.history.raw_state is None and not policy.history.visual
            policy.infer(upload)
            np.testing.assert_array_equal(policy.infer(request)["actions"],original)
            try:
                policy.infer(upload)
                raise AssertionError("Duplicate frame upload accepted")
            except ValueError:
                pass
            cases[label] = {k:out[k] for k in ("gamma_vis_last","freeze_fraction","delta_w_norm")}
            policy.reset()
        passed("real_small_model_forward_and_counterfactuals",cases)
        # Exercise exact learned freeze independently of eta=0.
        restored.mode="seq"; restored.seq.disable_vis_gate=False
        restored.seq.cf_eta_zero=restored.seq.cf_force_write=restored.seq.cf_shuffle_w=False
        restored.seq.write_gate.bias.value=jnp.array([-100.],jnp.float32)
        frozen=M2Policy(restored,num_steps=1)
        frozen.infer(upload)
        result=frozen.infer(request)
        assert result["freeze_fraction"]==1 and result["delta_w_norm"]==0
        passed("learned_exact_freeze_and_episode_reset")
    del model,restored,reference
    gc.collect()
    jax.clear_caches()

def test_environment():
    import_env = {**os.environ,"CUDA_VISIBLE_DEVICES":"","JAX_PLATFORMS":"cpu"}
    native = subprocess.run([str(SIM_PY),"-B","-c",
                             "import robomme; print(robomme.__file__)"],
                            env=import_env,capture_output=True,text=True,timeout=60,check=True)
    import_env["PYTHONPATH"] = f"{EVAL}:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{SIM}/src"
    check_code = (
        "import json,robomme,eval; from pathlib import Path; "
        "from env_runner import EnvRunner; from subgoal_predictor import build_subgoal_predictor,NullSubgoalPredictor; "
        "assert eval.Args().obs_horizon==16 and eval.Args().max_steps==1300; "
        "assert isinstance(build_subgoal_predictor(eval.Args(),Path('.')),NullSubgoalPredictor); "
        f"assert Path(robomme.__file__).resolve()==Path({str(SIM/'src/robomme/__init__.py')!r}); "
        f"r={{t:EnvRunner(t,Path('.')).num_episodes for t in {TASKS!r}}}; "
        "assert all(n>=20 for n in r.values()); "
        "print(json.dumps({'robomme':robomme.__file__,'runner':eval.__file__,'test_episodes':r}))")
    official = subprocess.run([str(SIM_PY),"-B","-c",check_code],env=import_env,
                              capture_output=True,text=True,timeout=90,check=True)
    (EVAL/"tests"/f"{socket.gethostname()}_imports.log").write_text(native.stdout+native.stderr+official.stdout+official.stderr)
    render = {}
    for name in ("eval_baseline_subset.py","run_official_server.py","run_baseline_800.py"):
        content = (Path("/media/fulei/fuleivla/acm_vla/scripts")/name).read_text()
        tree = ast.parse(content)
        variables = {}
        for node in ast.walk(tree):
            if isinstance(node,ast.Dict):
                for k,v in zip(node.keys,node.values):
                    if isinstance(k,ast.Constant) and isinstance(k.value,str) and any(
                        tag in k.value for tag in ("VK_","EGL","DISPLAY","SAPIEN")):
                        variables[k.value] = ast.literal_eval(v)
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Subscript) and isinstance(target.slice,ast.Constant):
                        key = target.slice.value
                        if isinstance(key,str) and any(tag in key for tag in ("VK_","EGL","DISPLAY","SAPIEN")):
                            variables[key] = ast.literal_eval(node.value)
        render[name] = variables
    assert render["eval_baseline_subset.py"]=={"VK_ICD_FILENAMES":"/etc/vulkan/icd.d/nvidia_icd.json"}
    assert render["run_baseline_800.py"]==render["eval_baseline_subset.py"]
    assert render["run_official_server.py"]=={}
    assert os.environ["VK_ICD_FILENAMES"]=="/etc/vulkan/icd.d/nvidia_icd.json"
    assert Path(os.environ["VK_ICD_FILENAMES"]).is_file()
    for script in ("eval_env.sh","auto_eval_after_train.sh"):
        subprocess.run(["bash","-n",str(EVAL/script)],check=True)
    for script in EVAL.glob("*.py"):
        compile(script.read_text(),str(script),"exec")
    run = "m2_ours" if socket.gethostname()=="aibox-rf1f0dc38610-7b97bf558-599tt" else "m2_nogate"
    gate = subprocess.run(["bash",str(EVAL/"auto_eval_after_train.sh"),"--check-only",run],
                           capture_output=True,text=True,check=False)
    assert gate.returncode in (0,3),(gate.returncode,gate.stderr)
    passed("environment_and_dry_run",{"native_robomme":native.stdout.strip(),
           "official":json.loads(official.stdout.splitlines()[-1]),"render_overrides":render,
           "explicit_EGL_overrides":"none in official scripts","bash_n":"PASS",
           "readiness":gate.stdout.strip(),"gpu_backend_disabled":True})

def test_results():
    from eval_robomme_suite import valid_result,base_result,read_result
    import argparse
    args=argparse.Namespace(task="BinFill",episode_id=0,run="m2_ours",occ_mode="none")
    row=base_result(args)
    row.update(outcome="success",success=True,steps=16,protocol_sha256="x",diagnostic_frames=17,
               latency_ms_p50=12.,mean_gamma_vis=.8,clean_gamma_vis=.8,freeze_fraction=0.)
    assert valid_result(row,"BinFill",0,"x")
    assert not valid_result({**row,"error":"transport failed"},"BinFill",0,"x")
    assert not valid_result({**row,"protocol_sha256":"other"},"BinFill",0,"x")
    assert not valid_result({**row,"diagnostic_frames":1},"BinFill",0,"x")
    assert not valid_result({**row,"success":False},"BinFill",0,"x")
    assert not valid_result({**row,"mean_gamma_vis":float("nan")},"BinFill",0,"x")
    assert not valid_result({**row,"timeout":True},"BinFill",0,"x")
    broken=EVAL/"tests"/f"{socket.gethostname()}_torn.json"
    broken.write_text('{"partial":')
    assert read_result(broken)=={}
    assert CATEGORIES["MoveCube"]=="Imitation"
    passed("resume_rejects_invalid_partial_or_foreign_results")

def test_queue_gates():
    # Execute the actual shell predicates with fake read-only GPU telemetry.
    text=(EVAL/"auto_eval_after_train.sh").read_text()
    predicates=text[text.index("training_exited() {"):text.index("if (( check_only ));")]
    root=EVAL/"tests"/f"gates_{socket.gethostname()}"
    ckpt=root/"runs/m2_ours/checkpoints/20000"
    (ckpt/"params").mkdir(parents=True,exist_ok=True)
    for name in ("_METADATA","manifest.ocdbt"):
        (ckpt/"params"/name).write_text("fixture")
    atomic_json(ckpt/"_CHECKPOINT_METADATA",{"commit_timestamp_nsecs":123})
    atomic_json(root/"runs/m2_ours/checkpoint.json",{"step":20000,"path":str(ckpt)})
    atomic_json(root/"runs/m2_ours/latest.json",{"step":20000})
    program = predicates + """
set -eu
M2_ROOT="$1"; checkpoint="$M2_ROOT/runs/m2_ours/checkpoints/20000"; run=m2_ours
gpu_value="499
0"
nvidia-smi() { printf '%s\\n' "$gpu_value"; }
train_pid=$$
if ready; then exit 10; fi
train_pid=999999999
[[ ! -e /proc/$train_pid ]]
ready
gpu_value="500
0"
if ready; then exit 11; fi
gpu_value="0"
if ready; then exit 12; fi
gpu_value="0
N/A"
if ready; then exit 13; fi
gpu_value="0
0"
ready
printf '%s' '{"commit_timestamp_nsecs":null}' > "$checkpoint/_CHECKPOINT_METADATA"
if ready; then exit 14; fi
printf '%s' '{"commit_timestamp_nsecs":123}' > "$checkpoint/_CHECKPOINT_METADATA"
ready
printf '%s' '{"step":19999}' > "$M2_ROOT/runs/m2_ours/latest.json"
if ready; then exit 15; fi
printf '%s' '{"step":20000}' > "$M2_ROOT/runs/m2_ours/latest.json"
ready
nvidia-smi() { return 1; }
if ready; then exit 16; fi
"""
    subprocess.run(["bash","-c",program,"bash",str(root)],check=True)
    passed("queue_fail_closed_gates",{"alive_training":"blocked","uncommitted_checkpoint":"blocked",
           "step_19999":"blocked","memory_499":"allowed","memory_500":"blocked",
           "missing_gpu_or_telemetry_error":"blocked"})

def main():
    assert os.environ["JAX_PLATFORMS"]=="cpu"
    assert jax.default_backend()=="cpu" and all(d.platform=="cpu" for d in jax.devices())
    passed("cpu_only_devices",[str(d) for d in jax.devices()])
    test_environment()
    test_results()
    test_queue_gates()
    fixture=test_parity()
    test_occlusion()
    test_model(fixture)
    REPORT["all_passed"]=True
    REPORT["host"]=socket.gethostname()
    REPORT["code_sha256"]={p.name:sha256(p) for p in sorted(EVAL.iterdir()) if p.suffix in (".py",".sh")}
    atomic_json(EVAL/"tests"/f"{socket.gethostname()}.json",REPORT)
    checksum="".join(f"{digest}  {name}\n" for name,digest in REPORT["code_sha256"].items())
    (EVAL/"tests"/f"{socket.gethostname()}.sha256").write_text(checksum)
    print("ALL ASSERTIONS PASSED",flush=True)

if __name__=="__main__":
    main()


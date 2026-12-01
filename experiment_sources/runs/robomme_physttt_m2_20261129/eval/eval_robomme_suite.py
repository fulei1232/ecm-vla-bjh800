#!/usr/bin/env python3
"""Fixed official RoboMME test cohort; isolated per-episode workers; resumable."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
from eval_common import (ROOT,EVAL,POLICY,SIM,SIM_PY,TASKS,CATEGORIES,SEED,MAX_STEPS,
                         VALID,BurstOcclusion,inside_eval,atomic_json,sha256)

def mean(values):
    return float(np.mean(values)) if values else None

def protocol(args):
    paths = [Path(__file__), EVAL/"serve_robomme_physttt.py", EVAL/"eval_common.py",
             ROOT/"source/robomme_data.py", ROOT/"source/robomme_physttt_pi0.py",
             POLICY/"examples/robomme/eval.py", POLICY/"examples/robomme/env_runner.py"]
    from openpi_client import msgpack_numpy
    import websockets.sync.client
    with websockets.sync.client.connect(f"ws://127.0.0.1:{args.port}",compression=None,
                                       max_size=None,open_timeout=10) as ws:
        server = msgpack_numpy.unpackb(ws.recv(timeout=20))
    expected = str((ROOT/"runs"/args.run/"checkpoints/20000").resolve())
    if server["checkpoint"] != expected or server["model_seed"] != SEED:
        raise ValueError(f"Wrong policy identity: {server}")
    expected_mode = "physttt" if args.run == "m2_ours" else "nogate"
    if server["mode"] != expected_mode or any(server[k] for k in ("cf_eta_zero","cf_force_write","cf_shuffle_w")):
        raise ValueError("Wave-1 requires unmodified matching evaluation arm")
    return {"version":1,"run":args.run,"tasks":args.tasks,"episode_ids":args.episode_ids,
            "dataset":"test","model_seed":SEED,"environment_seed":"official episode metadata",
            "occ_mode":args.occ_mode,"occ_prob":args.occ_prob,
            "occlusion_rule":"Bernoulli burst start at eligible frame; 2..4 frames; >=1 clean gap; both views",
            "action_horizon":20,"execution_horizon":16,"max_steps":MAX_STEPS,
            "categories":CATEGORIES,"server":server,
            "code_sha256":{str(p):sha256(p) for p in paths},
            "checkpoint_commit_sha256":sha256(Path(expected)/"_CHECKPOINT_METADATA"),
            "success_denominator":"all attempted episodes including errors",
            "gamma_statistics":"all uploaded execution observations, demos excluded, each frame counted once"}

def base_result(args):
    return dict(task=args.task,episode_id=args.episode_id,run=args.run,model_seed=SEED,
                category=CATEGORIES[args.task],condition="clean" if args.occ_mode=="none" else "occ_burst",
                success=False,steps=0,timeout=False,error="",outcome="error",
                latency_ms_p50=None,mean_gamma_vis=None,occ_gamma_vis=None,clean_gamma_vis=None,
                freeze_fraction=None,delta_w_norm_mean=None,diagnostic_frames=0)

def run_episode(args):
    # All rendering and physics construction happens only inside this gated worker.
    sys.path[:0] = [str(POLICY/"examples/robomme"),str(POLICY/"packages/openpi-client/src"),str(SIM/"src")]
    import robomme
    import eval as official
    from env_runner import EnvRunner
    from subgoal_predictor import build_subgoal_predictor, NullSubgoalPredictor
    assert Path(robomme.__file__).resolve() == (SIM/"src/robomme/__init__.py").resolve()
    assert Path(official.__file__).resolve() == (POLICY/"examples/robomme/eval.py").resolve()
    random.seed(SEED)
    np.random.seed(SEED)
    schedule = BurstOcclusion(args.task,args.episode_id,args.occ_mode,args.occ_prob)
    directory = inside_eval(args.attempt_dir)
    directory.mkdir(parents=True,exist_ok=True)
    row = base_result(args)
    row["occlusion_schedule_sha256"] = schedule.digest
    row["occlusion_seed"] = schedule.seed
    row["attempt_dir"] = str(directory)
    (directory/"occlusion_schedule.json").write_text(json.dumps(schedule.schedule))
    frame_records, inference_records = [], []
    start_time = time.monotonic()

    class Evaluator(official.EpisodeEvaluator):
        client = None
        runner = None

        def upload(self, fronts, wrists, states, flags, frame_start, exec_start_idx=0):
            response = self.client.add_buffer({"add_buffer":True, "images":np.stack(fronts),
                "wrist_images":np.stack(wrists), "state":np.stack(states).astype(np.float32),
                "occluded":flags, "frame_start":frame_start,"exec_start_idx":exec_start_idx})
            if not response.get("add_buffer_finished"):
                raise RuntimeError("History upload not acknowledged")
            if response["history_length"] != frame_start+len(fronts):
                raise RuntimeError("History acknowledgement length mismatch")
            with (directory/"frame_diagnostics.jsonl").open("a") as f:
                for record in response["frame_diagnostics"]:
                    frame_records.append(record)
                    f.write(json.dumps(record)+"\n")

        def get_action_chunk(self, client, state, img, wrist_img, robot_state, prompt, subgoal, exec_horizon):
            assert exec_horizon == 16 and subgoal is None
            if self.client is None:
                self.client = client
                self.upload(state.image_buffer,state.wrist_image_buffer,state.state_buffer,
                            self.runner.initial_flags,0,state.exec_start_idx)
            begin = time.monotonic()
            response = client.infer({"observation/image":img, "observation/wrist_image":wrist_img,
                                    "observation/state":robot_state,"prompt":prompt})
            latency = (time.monotonic()-begin)*1000
            actions = np.asarray(response["actions"])
            if actions.shape != (20,8) or not np.isfinite(actions).all():
                raise ValueError("Invalid action chunk")
            record = {k:float(response[k]) for k in ("gamma_vis_last","gamma_vis_mean","freeze_fraction","delta_w_norm")}
            record.update(execution_step=state.count,latency_ms=latency,
                          history_indices=np.asarray(response["history_indices"]).tolist(),
                          gamma_vis=np.asarray(response["gamma_vis"]).tolist())
            if not all(np.isfinite(record[k]) for k in ("latency_ms","gamma_vis_last","delta_w_norm")):
                raise FloatingPointError("Nonfinite policy diagnostics")
            inference_records.append(record)
            with (directory/"inference_diagnostics.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")
            return actions[:exec_horizon]

    class Runner(EnvRunner):
        control_steps = 0

        def get_init_obs(self):
            pre = super().get_init_obs()
            self.exec_start = len(pre["images"])-1
            self.initial_flags = []
            front, wrist = [], []
            for i,(a,b) in enumerate(zip(pre["images"],pre["wrist_images"],strict=True)):
                x,y,flag = schedule.apply(a,b,i-self.exec_start)
                front.append(x); wrist.append(y); self.initial_flags.append(flag)
            return {**pre,"images":front,"wrist_images":wrist}

        def step(self, action):
            obs, stop, outcome = super().step(action)
            self.control_steps += 1
            if outcome == "error" or any(x is None for x in obs):
                raise RuntimeError("Official EnvRunner.step reported simulator error")
            a,b,state = obs
            a,b,flag = schedule.apply(a,b,self.control_steps)
            # Stream every executed observation, including the final partial chunk.
            evaluator.upload([a],[b],[state],[flag],self.exec_start+self.control_steps)
            return (a,b,state),stop,outcome

    official_args = official.Args(host="127.0.0.1",port=args.port,model_seed=SEED,
                                 model_ckpt_id=20000,policy_name=args.run)
    assert official_args.obs_horizon == 16 and official_args.max_steps == MAX_STEPS
    evaluator = Evaluator(official_args,directory)
    runner = None
    try:
        predictor = build_subgoal_predictor(official_args,directory)
        assert isinstance(predictor,NullSubgoalPredictor)
        runner = Runner(args.task,directory,max_steps=MAX_STEPS)
        evaluator.runner = runner
        assert runner.num_episodes >= 20
        metadata = runner.env_builder.metadata_index[(args.task,args.episode_id)]
        atomic_json(directory/"episode_metadata.json",metadata)
        row["environment_seed"] = metadata["seed"]
        row["difficulty"] = metadata["difficulty"]
        runner.make_env(args.episode_id)
        outcome = evaluator.eval_each_episode(runner,predictor,directory)
        if outcome not in VALID:
            raise RuntimeError(f"Official evaluator returned {outcome!r}")
        row.update(outcome=outcome,success=outcome=="success",timeout=outcome=="timeout")
        if not inference_records or runner.control_steps < 1:
            raise RuntimeError("Episode finished without policy inference/control")
    except BaseException:
        row["error"] = traceback.format_exc()
        row["outcome"] = "error"
        row["success"] = False
        (directory/"error.log").write_text(row["error"])
    finally:
        if runner is not None:
            row["steps"] = runner.control_steps
            try:
                runner.close_env()
            except Exception:
                row["error"] += "\nCleanup: "+traceback.format_exc()
                row.update(outcome="error",success=False)
        if evaluator.client is not None:
            evaluator.client._ws.close()
    frames = [r for r in frame_records if r["execution_step"] >= 0]
    row.update(latency_ms_p50=float(np.median([r["latency_ms"] for r in inference_records])) if inference_records else None,
               mean_gamma_vis=mean([r["gamma_vis"] for r in frames]),
               occ_gamma_vis=mean([r["gamma_vis"] for r in frames if r["occluded"]]),
               clean_gamma_vis=mean([r["gamma_vis"] for r in frames if not r["occluded"]]),
               freeze_fraction=mean([float(r["frozen"]) for r in frames]),
               delta_w_norm_mean=mean([r["delta_w_norm"] for r in inference_records]),
               diagnostic_frames=len(frames),elapsed_seconds=time.monotonic()-start_time)
    atomic_json(directory/"result.json",row)
    return 0 if row["outcome"] in VALID and not row["error"] else 1

def read_result(path):
    try:
        row = json.loads(Path(path).read_text())
        return row if isinstance(row,dict) else {}
    except (OSError,ValueError):
        return {}

def valid_result(row, task, episode_id, fingerprint):
    required = {"success","steps","timeout","error","latency_ms_p50","mean_gamma_vis",
                "occ_gamma_vis","clean_gamma_vis","freeze_fraction"}
    return (required <= row.keys() and row.get("task")==task and row.get("episode_id")==episode_id
            and row.get("protocol_sha256")==fingerprint and row.get("outcome") in VALID
            and isinstance(row["success"],bool) and row["success"]==(row["outcome"]=="success")
            and isinstance(row["steps"],int) and 0<row["steps"]<=MAX_STEPS+1 and not row["error"]
            and isinstance(row["timeout"],bool) and row["timeout"]==(row["outcome"]=="timeout")
            and all(isinstance(row[k],(int,float)) and np.isfinite(row[k])
                    for k in ("latency_ms_p50","mean_gamma_vis","freeze_fraction"))
            and row["latency_ms_p50"]>=0 and 0<=row["mean_gamma_vis"]<=1 and 0<=row["freeze_fraction"]<=1
            and all(row[k] is None or (isinstance(row[k],(int,float)) and np.isfinite(row[k]) and 0<=row[k]<=1)
                    for k in ("occ_gamma_vis","clean_gamma_vis"))
            and row.get("diagnostic_frames")==row["steps"]+1)

def refresh(directory, args, fingerprint):
    rows = []
    for task in args.tasks:
        for episode_id in args.episode_ids:
            path = directory/"episodes"/task/f"ep{episode_id}.json"
            if path.exists():
                row = read_result(path)
                if ({"task","episode_id","category","success","timeout","error","outcome"} <= row.keys()
                    and row.get("protocol_sha256") == fingerprint):
                    rows.append(row)
    def summary(name, group):
        successes = sum(r["success"] for r in group)
        return {"name":name,"attempted":len(group),"success":successes,
                "timeout":sum(r["timeout"] for r in group),
                "errors":sum(bool(r["error"]) or r["outcome"] not in VALID for r in group),
                "success_rate":successes/len(group) if group else None}
    by_task = [summary(t,[r for r in rows if r["task"]==t]) for t in args.tasks]
    by_category = [summary(c,[r for r in rows if r["category"]==c]) for c in dict.fromkeys(CATEGORIES.values())]
    all_results = {"planned":len(args.tasks)*len(args.episode_ids),"completed":len(rows),
                   "overall":summary("all",rows),"by_task":by_task,"by_category":by_category,
                   "protocol_sha256":fingerprint}
    atomic_json(directory/"summary.json",all_results)
    for label,table in (("by_task",by_task),("by_category",by_category)):
        target = directory/f"{label}.csv"
        temporary = target.with_suffix(".csv.tmp")
        with temporary.open("w") as f:
            writer = csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader(); writer.writerows(table)
        temporary.replace(target)
    return all_results

def stop_group(child):
    if child is None or child.poll() is not None:
        return
    os.killpg(child.pid,signal.SIGTERM)
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL)
        child.wait(timeout=10)

def run_suite(args):
    directory = inside_eval(args.output)
    directory.mkdir(parents=True,exist_ok=True)
    manifest = protocol(args)
    target = directory/"protocol.json"
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise RuntimeError("Resume protocol/checkpoint/code differs from sealed result directory")
    atomic_json(target,manifest)
    fingerprint = sha256(target)
    refresh(directory,args,fingerprint)
    child = None
    failures = 0
    def interrupted(signum,frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM,interrupted)
    try:
        for task in args.tasks:
            for episode_id in args.episode_ids:
                path = directory/"episodes"/task/f"ep{episode_id}.json"
                if path.exists() and valid_result(read_result(path),task,episode_id,fingerprint):
                    print(f"SKIP {task} ep{episode_id}",flush=True)
                    continue
                attempt = directory/"attempts"/task/f"ep{episode_id}"/str(time.time_ns())
                attempt.mkdir(parents=True)
                command = [str(SIM_PY),"-B","-u",str(Path(__file__).resolve()),"--worker",
                           "--run",args.run,"--task",task,"--episode-id",str(episode_id),
                           "--port",str(args.port),"--occ-mode",args.occ_mode,"--occ-prob",str(args.occ_prob),
                           "--attempt-dir",str(attempt)]
                begin = time.monotonic()
                with (attempt/"console.log").open("w") as log:
                    child = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL,start_new_session=True,cwd=EVAL)
                    atomic_json(attempt/"process.json",{"pid":child.pid,"command":command})
                    wall_timeout = False
                    try:
                        code = child.wait(timeout=args.timeout_seconds)
                    except subprocess.TimeoutExpired:
                        wall_timeout = True
                        stop_group(child)
                        code = child.returncode
                result_path = attempt/"result.json"
                if result_path.exists():
                    row = read_result(result_path)
                    if not {"outcome","error","success","steps","timeout"} <= row.keys():
                        row = base_result(argparse.Namespace(**{**vars(args),"task":task,"episode_id":episode_id}))
                        row["error"] = "Malformed worker result"
                else:
                    row = base_result(argparse.Namespace(**{**vars(args),"task":task,"episode_id":episode_id}))
                    row.update(outcome="wall_timeout" if wall_timeout else "process_error",
                               timeout=wall_timeout,error=f"Worker exit={code}; durable result missing",
                               elapsed_seconds=time.monotonic()-begin,attempt_dir=str(attempt))
                if code != 0 and not row["error"]:
                    row.update(success=False,outcome="process_error",error=f"Worker exit={code}")
                row["protocol_sha256"] = fingerprint
                if row["outcome"] in VALID and not valid_result(row,task,episode_id,fingerprint):
                    row.update(success=False,outcome="process_error",error=row["error"] or "Incomplete/invalid episode diagnostics")
                atomic_json(path,row)
                summary = refresh(directory,args,fingerprint)
                ok = valid_result(row,task,episode_id,fingerprint)
                failures = 0 if ok else failures+1
                print(json.dumps({"task":task,"episode_id":episode_id,"outcome":row["outcome"],
                                  "steps":row["steps"],"completed":summary["completed"],
                                  "error":row["error"][-800:]}),flush=True)
                if failures >= (1 if args.smoke else 3):
                    raise RuntimeError("Infrastructure errors; queue stopped, results retained")
        summary = refresh(directory,args,fingerprint)
        return 0 if summary["completed"]==summary["planned"] and summary["overall"]["errors"]==0 else 1
    finally:
        stop_group(child)

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",choices=("m2_ours","m2_nogate"),required=True)
    p.add_argument("--port",type=int,default=28671)
    p.add_argument("--occ-mode",choices=("none","burst"),default="none")
    p.add_argument("--occ-prob",type=float,default=.30)
    p.add_argument("--tasks",default=",".join(TASKS))
    p.add_argument("--episode-ids",default=",".join(map(str,range(20))))
    p.add_argument("--output",type=Path)
    p.add_argument("--timeout-seconds",type=int,default=2400)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--worker",action="store_true")
    p.add_argument("--task",choices=TASKS)
    p.add_argument("--episode-id",type=int)
    p.add_argument("--attempt-dir",type=Path)
    a = p.parse_args()
    a.tasks,a.episode_ids = a.tasks.split(","),[int(x) for x in a.episode_ids.split(",")]
    if not a.tasks or not set(a.tasks)<=set(TASKS) or len(set(a.tasks))!=len(a.tasks):
        p.error("Invalid task list")
    if not a.episode_ids or not set(a.episode_ids)<=set(range(20)) or len(set(a.episode_ids))!=len(a.episode_ids):
        p.error("Official test episode IDs must be unique and within 0..19")
    if not 0<=a.occ_prob<=1 or a.timeout_seconds<1:
        p.error("Invalid probability/timeout")
    if a.worker and (a.task is None or a.episode_id not in range(20) or a.attempt_dir is None):
        p.error("Worker requires task, episode ID, attempt directory")
    if not a.worker and a.output is None:
        p.error("--output required")
    return a

if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_episode(args) if args.worker else run_suite(args))

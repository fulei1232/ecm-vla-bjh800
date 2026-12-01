"""Frozen execution regression; count branch is observational and cannot affect decisions."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import ExitStack
import hashlib,json,os,subprocess,time,urllib.request
from pathlib import Path
import numpy as np
from settings import *
from prepare import occupy_unused
from closed_loop_validate import audit_episode,SEEDS

def lane(gpu):
 rows=[];seeds=SEEDS[gpu::4];d=R/f'closed_loop/lane{gpu}';d.mkdir(parents=True,exist_ok=False)
 context=d/'context.json';port=35020+gpu;selected=json.loads((R/'selected_event.json').read_text())
 env={**environment(),'COUNT_ACTION_CHUNK':'4','CUDA_VISIBLE_DEVICES':str(gpu)}
 with (d/'server.log').open('w') as log:
  server=subprocess.Popen([PY,'-u',str(R/'serve_event.py'),'--checkpoint',str(FROZEN),'--count-checkpoint',selected['checkpoint'],'--event-threshold',str(selected['threshold']),'--port',str(port),'--context',str(context),'--seed',str(seeds[0])],cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT)
  try:
   opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));deadline=time.monotonic()+600
   while True:
    if server.poll() is not None:raise RuntimeError(f'server lane{gpu} exited')
    try:
     with opener.open(f'http://127.0.0.1:{port}/healthz',timeout=2) as resp:
      if resp.read()==b'OK\n':break
    except OSError:pass
    if time.monotonic()>deadline:raise TimeoutError('server startup')
    time.sleep(2)
   for seed in seeds:
    context.with_suffix('.seed.json').write_text(json.dumps({'seed':seed}));out=R/f'closed_loop/normal/seed{seed}';out.mkdir(parents=True,exist_ok=False)
    with (out/'client.log').open('w') as f:
     subprocess.run([SIM,'-u',str(OLD/'observe_configured.py'),'--port',str(port),'--task','count','--episode','0','--split','train','--seed','4100000','--arm','k0','--checkpoint',str(FROZEN),'--context',str(context),'--out',str(out)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
    row=audit_episode(out,'isolated_count','normal',seed)
    old=OLD/f'closed_loop/frozen/normal/seed{seed}'
    current=[json.loads(x) for x in (out/'filter_trace.jsonl').read_text().splitlines()];prior=[json.loads(x) for x in (old/'filter_trace.jsonl').read_text().splitlines()]
    assert len(current)==len(prior),(seed,len(current),len(prior))
    err=max(float(abs(np.asarray(a['raw_actions'])[:,:7]-np.asarray(b['raw_actions'])[:,:7]).max()) for a,b in zip(current,prior))
    signs=all(np.array_equal(np.asarray(a['raw_actions'])[:,7]>0,np.asarray(b['raw_actions'])[:,7]>0) for a,b in zip(current,prior))
    command_err=max(float(abs(np.asarray(a['executed_actions'])-np.asarray(b['executed_actions'])).max()) for a,b in zip(current,prior))
    row.update(first4_joint_max_difference_from_original=err,first4_gripper_signs_match=signs,executed_first4_max_difference=command_err,
     original_result=json.loads((old/'result.json').read_text()))
    rows.append(row)
  finally:
   if server.poll() is None:
    server.terminate()
    try:server.wait(timeout=20)
    except subprocess.TimeoutExpired:server.kill();server.wait()
 return rows

def main():
 assert json.loads((R/'offline_gate.json').read_text())['passed']
 with occupy_unused('1,2,3'),(R/'logs/first4_parity.log').open('w') as log:
  subprocess.run([PY,'-u',str(R/'parity.py')],env={**environment(),'CUDA_VISIBLE_DEVICES':'0'},cwd=POLICY,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
 protocol={'actor':str(FROZEN),'policy_seeds':SEEDS,'layout_seed':4100000,'N':2,'chunk':4,'joint_alpha':.5,'count_changes_actions':False,'offline_count_passed':json.loads((R/'offline_gate.json').read_text())['passed'],
  'purpose':'Restore and verify original execution; observational count diagnostics only, no decision adapter or oracle stop.'}
 (R/'closed_loop_protocol.json').write_text(json.dumps(protocol,indent=2));rows=[]
 with ExitStack() as reservations,ThreadPoolExecutor(max_workers=4) as pool:
  fs={pool.submit(lane,gpu):gpu for gpu in range(4)}
  for i,f in enumerate(as_completed(fs)):
   rows.extend(f.result())
   if i<3:reservations.enter_context(occupy_unused(str(fs[f])))
 success=sum(x['outcome']=='success' for x in rows)
 execution=success==6 and all(x['first4_joint_max_difference_from_original']<=1e-6 and x['first4_gripper_signs_match'] for x in rows)
 count_closed=all(x['count_readout_accuracy_all_queries']>=.95 and x['count_readout_accuracy_ready_queries']>=.95 for x in rows)
 result={'protocol':protocol,'successes':success,'trials':len(rows),'execution_gate':execution,'count_closed_gate':count_closed,'rows':rows}
 (R/'closed_loop_results.json').write_text(json.dumps(result,indent=2))
 gate={'passed':execution and count_closed and protocol['offline_count_passed'],'execution_passed':execution,'count_closed_passed':count_closed,'count_offline_passed':protocol['offline_count_passed'],'adapter_connected':False}
 (R/'final_gate.json').write_text(json.dumps(gate,indent=2));print('stage_gate',gate,flush=True)
if __name__=='__main__':main()

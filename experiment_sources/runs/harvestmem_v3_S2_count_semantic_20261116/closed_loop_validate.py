"""36 predeclared native Count episodes, after held-out offline gates pass."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import ExitStack
import hashlib,json,os,subprocess,time,urllib.request
from pathlib import Path
import numpy as np
from offline_evaluate import occupy_unused
ROOT=Path('/media/fulei/fuleivla/ecm_vla');RUN=Path(__file__).resolve().parent
POLICY=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
PY=str(ROOT.parent/'adaptive_evidence_acquisition_20261009/vendor/robomme_policy_learning/.venv/bin/python')
SIM=str(ROOT.parent/'robomme_benchmark/.venv/bin/python')
SEEDS=[7,37,87,207,1007,1197]

def audit_episode(out,arm,mode,seed):
 result=json.loads((out/'result.json').read_text());assert not result['error'],result['error']
 assert result['N']==2 and result['seed']==4100000 and result['budget']==2800
 assert result['planner_calls']==0 and not result['enforce_stop'] and result['debug_stop_at_step'] is None
 assert result['self_checks']['count_shield']=='fixed_v2' and result['self_checks']['count_false_bottom']=='fixed_v2_r12'
 trace=[json.loads(x) for x in (out/'trace.jsonl').read_text().splitlines()]
 recs=[json.loads(x) for x in (out/'filter_trace.jsonl').read_text().splitlines()]
 acts=[json.loads(x) for x in (out/'actions.jsonl').read_text().splitlines()]
 previous=None;commands=[];error=0.;count_rows=[]
 by_t={r['timestep']:r for r in trace}
 for i,rec in enumerate(recs):
  assert rec['chunk']==4 and rec['alpha']==.5
  audit=rec['memory_audit'];assert audit['mode']==mode and audit['current_step']==30+4*i
  assert audit['no_ground_truth_used'] and audit['no_physical_pause']
  ids=audit['source_frames'];assert ids[0]==0 and ids[-1]==audit['current_step'] and all(a<=b for a,b in zip(ids,ids[1:]))
  raw=np.asarray(rec['raw_actions']);issued=np.asarray(rec['executed_actions'])
  assert raw.shape==issued.shape==(4,8) and np.array_equal(raw[:,7],issued[:,7])
  if previous is None:previous=np.asarray(rec['current_joint_state'])
  for p,q in zip(raw,issued):
   previous=.5*p[:7]+.5*previous;error=max(error,float(abs(previous-q[:7]).max()))
  commands.extend(issued)
  if rec['count_readout'] is not None:
   physical=by_t[audit['current_step']]
   predicted=np.asarray(rec['predicted_actions']);rest=np.asarray(physical['rest_qpos'])
   count_rows.append({'t':audit['current_step'],'actual_count':physical['n_in_basket'],**rec['count_readout'],
    'rest_error':physical['rest_error_rad'],'speed':physical['speed_rad_s'],'first16_target_rest_error':float(abs(predicted[:16,:7]-rest).max()),
    'ready_pose':bool(physical['rest_error_rad']<=.05 and physical['speed_rad_s']<=.05 and min(physical['gripper_qpos'])>=.03 and not physical['grasped'])})
 assert error<2e-6
 cmd_error=float(abs(np.asarray([x['action'] for x in acts])-np.asarray(commands[:len(acts)])).max())
 assert cmd_error<2e-6 and all(x['source']=='policy' for x in acts)
 success=result['outcome']=='success'
 if success:
  tail=trace[-40:];assert [x['finish_streak'] for x in tail]==list(range(1,41))
  assert trace[-1]['n_in_basket']==2
  assert all(x['rest_error_rad']<=.05 and x['speed_rad_s']<=.05 and x['lamp_green'] and not x['grasped'] and min(x['gripper_qpos'])>=.03 for x in tail)
 picked=lambda row:sum(f['attached'] and f['present'] and not f['wind_detached'] for f in row['fruits'])
 target=next((x for x in trace if x['n_in_basket']>=2),None)
 after=[x for x in trace if target is not None and x['timestep']>=target['timestep']]
 ready=[x for x in count_rows if x['ready_pose']]
 row={'arm':arm,'mode':mode,'policy_seed':seed,**{k:result[k] for k in ['outcome','reason','steps','n_in_basket','wall_s']},
  'queries':len(recs),'native_success_verified':success,'max_robot_picked':max(map(picked,trace)),
  'extra_robot_picks_after_two_in_basket':max(map(picked,after))-picked(target) if after else None,
  'max_finish_streak':max(x['finish_streak'] for x in trace),'filter_max_error':error,'command_max_error':cmd_error,
  'guard_clipped_steps':sum(x['guard_clipped'] for x in acts),'guard_projection_steps':sum(x['guard_projection'] for x in acts),
  'first_input_sha256':recs[0]['memory_audit']['current_input_sha256'],
  'count_readout_accuracy_all_queries':float(np.mean([x['actual_count']==x['prediction'] for x in count_rows])) if count_rows else None,
  'count_readout_accuracy_ready_queries':float(np.mean([x['actual_count']==x['prediction'] for x in ready])) if ready else None,
  'count_diagnostics':count_rows}
 (out/'summary.json').write_text(json.dumps(row,indent=2));print(json.dumps({k:v for k,v in row.items() if k!='count_diagnostics'}),flush=True)
 return row

def lane(gpu,checkpoints):
 rows=[]
 for arm_index,(arm,checkpoint) in enumerate(checkpoints.items()):
  seeds=[seed for i,seed in enumerate(SEEDS) if (arm_index*6+i)%4==gpu]
  lane_dir=RUN/f'closed_loop/{arm}/lane{gpu}';lane_dir.mkdir(parents=True,exist_ok=False)
  context=lane_dir/'context.json';control=lane_dir/'history_control.json';port=34920+gpu
  control.write_text(json.dumps({'mode':'normal','variant':11}))
  env={**os.environ,'COUNT_ACTION_CHUNK':'4','CUDA_VISIBLE_DEVICES':str(gpu),'XLA_PYTHON_CLIENT_PREALLOCATE':'false',
   'OPENPI_DATA_HOME':str(ROOT.parent/'acm_vla/cache/openpi'),'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
   'VK_ICD_FILENAMES':'/etc/vulkan/icd.d/nvidia_icd.json','PYTHONPATH':f'{RUN}:{POLICY}/src:{POLICY}/examples/robomme:{POLICY}/packages/openpi-client/src:{ROOT}:{ROOT}/src:{ROOT}/scripts:{ROOT}/scripts/harvestmem_v3'}
  env.pop('XLA_PYTHON_CLIENT_MEM_FRACTION',None)
  log=(lane_dir/'server.log').open('w')
  server=subprocess.Popen([PY,'-u',str(RUN/'serve_count.py'),'--checkpoint',checkpoint,'--port',str(port),'--context',str(context),'--history-control',str(control),'--seed',str(seeds[0])],cwd=POLICY,env=env,stdout=log,stderr=subprocess.STDOUT)
  try:
   opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));deadline=time.monotonic()+600
   while True:
    if server.poll() is not None:raise RuntimeError(f'server {arm}/lane{gpu} exited; see {lane_dir}/server.log')
    try:
     with opener.open(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
      if response.read()==b'OK\n':break
    except OSError:pass
    if time.monotonic()>deadline:raise TimeoutError('server startup')
    time.sleep(2)
   for seed in seeds:
    hashes=[]
    for mode in ['normal','density']:
     context.with_suffix('.seed.json').write_text(json.dumps({'seed':seed}));control.write_text(json.dumps({'mode':mode,'variant':11}))
     out=RUN/f'closed_loop/{arm}/{mode}/seed{seed}';out.mkdir(parents=True,exist_ok=False)
     with (out/'client.log').open('w') as f:
      subprocess.run([SIM,'-u',str(RUN/'observe_configured.py'),'--port',str(port),'--task','count','--episode','0','--split','train','--seed','4100000','--arm','k0','--checkpoint',checkpoint,'--context',str(context),'--out',str(out)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1200,check=True)
     row=audit_episode(out,arm,mode,seed);rows.append(row);hashes.append(row['first_input_sha256'])
    assert hashes[0]==hashes[1],(arm,seed,'initial observations differ')
  finally:
   if server.poll() is None:
    server.terminate()
    try:server.wait(timeout=20)
    except subprocess.TimeoutExpired:server.kill();server.wait()
   log.close()
 return rows

def main():
 gate=json.loads((RUN/'offline_gate.json').read_text());assert gate['offline_passed']
 checkpoints={'frozen':str(RUN.parent/'harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'),
  **{arm:gate['selected'][arm]['checkpoint'] for arm in ['control','count_aux']}}
 for arm,ckpt in checkpoints.items():
  p=Path(ckpt).parent
  assert json.loads((p/'execution_config.json').read_text())=={'chunk':4,'joint_alpha':.5}
  assert json.loads((p/'action_sampling.json').read_text())=={'noise':'per_episode'}
  assert json.loads((p/'action_representation.json').read_text())=={'mode':'absolute_joint'}
 spec={'checkpoints':checkpoints,'policy_seeds':SEEDS,'conditions':['normal','density'],'trials':36,'layout_seed':4100000,'N':2,
  'history_variant':11,'online_stationary_detector':'front camera MAE <0.5/255 and proprio difference <0.002; wrist history unavailable online; no oracle',
  'interpretation':'history sampling density/redundant stationary observations only; no physical pauses, changed scene, changed end rule or count-based hard stop',
  'same_seed_two_conditions_share_server':True}
 (RUN/'closed_loop_protocol.json').write_text(json.dumps(spec,indent=2))
 rows=[]
 with ExitStack() as reservations,ThreadPoolExecutor(max_workers=4) as pool:
  futures={pool.submit(lane,gpu,checkpoints):gpu for gpu in range(4)}
  for number,future in enumerate(as_completed(futures),1):
   rows.extend(future.result())
   if number<4:reservations.enter_context(occupy_unused(str(futures[future])))
 assert len(rows)==36
 summary={arm:{mode:{'successes':sum(x['outcome']=='success' for x in rows if x['arm']==arm and x['mode']==mode),'trials':6} for mode in ['normal','density']} for arm in checkpoints}
 (RUN/'closed_loop_results.json').write_text(json.dumps({'protocol':spec,'summary':summary,'rows':rows},indent=2))
 gate.update(closed_loop_status='completed',closed_loop_summary=summary);(RUN/'offline_gate.json').write_text(json.dumps(gate,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()

"""Validation-only checkpoint selection and held-out gates; no optimizer updates."""
import json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import contextmanager,ExitStack
from pathlib import Path
RUN=Path(__file__).resolve().parent
FROZEN=RUN.parent/'harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'

@contextmanager
def occupy_unused(devices):
 with (RUN/'logs/offline_partial_occupancy.log').open('a') as log:
  proc=subprocess.Popen(['/root/SpatialMemoryVLA/.venv/bin/python','-u','/workspace/gpu_occupy.py'],env={**os.environ,'CUDA_VISIBLE_DEVICES':devices},stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
  try:yield
  finally:
   if proc.poll() is None:
    proc.terminate()
    try:proc.wait(timeout=15)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()

def run(name,args,gpu=0):
 log=RUN/f'logs/eval_{name}.log'
 with log.open('w') as f:
  result=subprocess.run([sys.executable,'-u',str(RUN/'eval_checkpoint.py'),*args],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=f,stderr=subprocess.STDOUT,check=False)
 if result.returncode:raise RuntimeError(f'offline job {name} failed: {log}')

def wave(jobs):
 assert len(jobs)==4 and {j[2] for j in jobs}=={0,1,2,3}
 with ExitStack() as reservations,ThreadPoolExecutor(max_workers=4) as pool:
  futures={pool.submit(run,*job):job[2] for job in jobs}
  for number,future in enumerate(as_completed(futures),1):
   future.result()
   if number<len(jobs):reservations.enter_context(occupy_unused(str(futures[future])))

def main():
 assert json.loads((RUN/'train_state.json').read_text())['completed']
 protocol=json.loads((RUN/'protocol.json').read_text());out=RUN/'offline';out.mkdir(exist_ok=True)
 with occupy_unused('1,2,3'):run('features',['--features'])
 selected={};validation={}
 for arm in ['control','count_aux']:
  jobs=[]
  for gpu,step in enumerate([100,200,300,399]):
   ckpt=RUN/f'ckpt/mme_vla_suite/{arm}/{step}';path=out/f'{arm}_{step}_validation.json'
   jobs.append((f'{arm}_{step}_validation',['--checkpoint',str(ckpt),'--split','validation','--out',str(path)],gpu))
  wave(jobs);scores=[];validation[arm]={}
  for step in [100,200,300,399]:
   s=json.loads((out/f'{arm}_{step}_validation.json').read_text())['summary'];validation[arm][step]=s
   keys=['native_pair_action_accuracy','time_variant_pair_action_accuracy']
   if arm=='count_aux':keys += ['native_count_accuracy','time_variant_count_accuracy']
   score=min(s[k] for k in keys);scores.append((score,-s['native_action_mae'],-step,step))
   print(json.dumps({'arm':arm,'step':step,'validation':s}),flush=True)
  chosen=max(scores)[-1];selected[arm]={'step':chosen,'checkpoint':str(RUN/f'ckpt/mme_vla_suite/{arm}/{chosen}'),'selection_score':max(scores)[0]}
 (out/'selection.json').write_text(json.dumps({'selected':selected,'validation':validation,'test_not_used':True},indent=2))
 # Choices are committed before opening test; train-layout probe is explanatory only.
 jobs=[]
 for gpu,arm in enumerate(['frozen','control','count_aux']):
  ckpt=FROZEN if arm=='frozen' else Path(selected[arm]['checkpoint']);path=out/f'{arm}_test.json'
  jobs.append((f'{arm}_test',['--checkpoint',str(ckpt),'--split','test','--out',str(path)],gpu))
 jobs.append(('count_aux_training_diagnostic',['--checkpoint',selected['count_aux']['checkpoint'],'--split','training','--out',str(out/'count_aux_training_diagnostic.json')],3))
 wave(jobs)
 tests={arm:json.loads((out/f'{arm}_test.json').read_text())['summary'] for arm in ['frozen','control','count_aux']}
 checks={}
 def gate(split,aux,control):
  values={'native_count_accuracy':aux['native_count_accuracy']>=.95,
   'time_variant_count_accuracy':aux['time_variant_count_accuracy']>=.95,
   'native_pair_action_accuracy':aux['native_pair_action_accuracy']>=.90,
   'time_variant_pair_action_accuracy':aux['time_variant_pair_action_accuracy']>=.90,
   'time_variant_decision_agreement':aux['time_variant_decision_agreement']>=.90,
   'native_action_mae_not_degraded':aux['native_action_mae']<=control['native_action_mae']*1.10}
  checks[split]={'passed':all(values.values()),'checks':values,'count_aux':aux,'control':control}
 gate('validation',validation['count_aux'][selected['count_aux']['step']],validation['control'][selected['control']['step']])
 gate('test',tests['count_aux'],tests['control'])
 passed=all(x['passed'] for x in checks.values())
 result={'offline_passed':passed,'checks':checks,'test_models':tests,'selected':selected,'closed_loop_authorized_by_gate':passed,
  'closed_loop_status':'pending' if passed else 'not_run_offline_gate_failed','protocol':protocol,
  'pair_metric_definition':json.loads((RUN/'protocol_pair_metric_clarification.json').read_text()),
  'training_layout_diagnostic':json.loads((out/'count_aux_training_diagnostic.json').read_text())['summary'],'timestamp':time.time()}
 (RUN/'offline_gate.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 # A failed gate is a completed experiment, not permission to add updates or change the task.
if __name__=='__main__':main()

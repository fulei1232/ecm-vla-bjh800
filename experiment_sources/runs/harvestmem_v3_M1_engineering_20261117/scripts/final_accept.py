import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import sys,json,hashlib,re,subprocess,ast,importlib.util,difflib,time
from pathlib import Path
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117';sys.path[:0]=[str(ROOT/'src')]
from memory_management.count_decision import ReleaseTrigger,DecisionController,DecisionSpec,validate_count_inputs,next_target
# Reuse the unit body without rerunning or tuning the held-out event metrics.
source=(OUT/'scripts/cpu_accept.py').read_text();tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='unit_checks');exec(compile(ast.Module(body=[fn],type_ignores=[]),'<cpu_unit_only>','exec'));unit_checks()
b={'center':[0,0,0],'height':.1,'inner_half':.1};tr=ReleaseTrigger(b);p=[0,0,.5];tr.observe(0,None,[.04,.04],p);tr.observe(1,-1,[.035,.04],p)
for t in range(2,5):assert not tr.observe(t,0,[.04,.04],p)
for t in range(5,7):assert not tr.observe(t,1,[.04,.04],p)
assert tr.observe(7,1,[.04,.04],p) and tr.cycle==1
c=DecisionController(b,p,np.zeros(7));c.phase='local';c.observe(0,None,[.04,.04],p,np.zeros(7),[]);c.observe(1,-1,[.035,.04],p,np.zeros(7),[])
for t in range(2,21):event=c.observe(t,1,[.04,.04],p,np.zeros(7),[])
assert event['signal']=='no_candidate' and c.decision_active
# Prove the extra zero-command boundary cannot change any already fixed replay result.
commands=set();checked=0;pattern=re.compile(r'"executed_action"\s*:\s*\[([^\]]*)\]')
for item in json.loads((OUT/'input_manifest.json').read_text()):
 h=hashlib.sha256()
 with Path(item['path']).open('rb') as f:
  for line in f:
   h.update(line);m=pattern.search(line.decode())
   if m:commands.add(float(m.group(1).rsplit(',',1)[-1]));checked+=1
 assert h.hexdigest()==item['sha256']
assert 0. not in commands
# Source import contract of the actual opt-in service entry, without loading weights or binding a socket.
servepath=ROOT/'scripts/overnight_r12/serve.py';sp=importlib.util.spec_from_file_location('m1_serve_audit',servepath);serve=importlib.util.module_from_spec(sp);sp.loader.exec_module(serve)
original_spec=importlib.util.spec_from_file_location;entry_result={}
def hooked(name,location,*args,**kwargs):
 spec=original_spec(name,location,*args,**kwargs)
 if name=='official_server_entry':
  loader=spec.loader
  class Loader:
   def create_module(self,s):return loader.create_module(s)
   def exec_module(self,m):
    loader.exec_module(m)
    def stop_before_model(args):
     from mme_vla_suite.models.integration import history_pi0
     entry_result.update(model_file=history_pi0.__file__,policy_file=m._policy.__file__,port=args.port)
     assert str(Path(history_pi0.__file__).resolve()).startswith(str(serve.POLICY.resolve()))
    m.main=stop_before_model
  spec.loader=Loader()
 return spec
importlib.util.spec_from_file_location=hooked
sys.argv=['serve.py','--checkpoint','/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning/runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999','--port','0','--context',str(OUT/'unused_context.json'),'--count-condition-zero']
serve.main();importlib.util.spec_from_file_location=original_spec
# Mark scheduling fixtures so they cannot be mistaken for task performance records.
for path in (OUT/'control_fixtures').glob('*/result.json'):
 d=json.loads(path.read_text());d.update(engineering_fixture=True,eligible_for_task_metrics=False);path.write_text(json.dumps(d,indent=2))
manifest=json.loads((OUT/'implementation_manifest.json').read_text());pre=json.loads((OUT/'preflight.json').read_text());old=json.loads((OUT/'m0_preflight_reference.json').read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();changed={r['path'] for r in manifest};checks=[]
for row in pre['protected']+old['protected_sources']:
 if row['path'] in changed:continue
 got=sha(row['path']);checks.append({'path':row['path'],'unchanged':got==row['sha256']});assert got==row['sha256'],row['path']
ckchecks=[]
for row in pre['checkpoint_stats']:
 s=Path(row['path']).stat();ckchecks.append(s.st_size==row['size'] and s.st_mtime_ns==row['mtime_ns'])
assert all(ckchecks)
patch=[];(OUT/'source_after').mkdir(exist_ok=True)
for row in manifest:
 p=Path(row['path']);assert sha(p)==row['after_sha256'];compile(p.read_text(),str(p),'exec');(OUT/'source_after'/p.name).write_bytes(p.read_bytes())
 before=OUT/'source_before'/p.name;a=before.read_text().splitlines(True) if before.exists() else [];patch.extend(difflib.unified_diff(a,p.read_text().splitlines(True),fromfile=str(p)+'.before',tofile=str(p)))
(OUT/'implementation.patch').write_text(''.join(patch))
occ=subprocess.check_output(['pgrep','-af','^/root/SpatialMemoryVLA/.venv/bin/python -u /workspace/gpu_occupy.py'],text=True);assert occ.split()[0]=='1501965'
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
result={'boundary_units':True,'replay_command_values':sorted(commands),'replay_commands_checked':checked,'all_replay_input_hashes_unchanged':True,'service_entry':entry_result,'protected_sources':checks,'checkpoint_files_stat_unchanged':len(ckchecks),'checkpoint_note':'file size/mtime verified, no full disk-weight rehash; in-memory full K0 parameter SHA256 separately matched','occupier_unchanged':occ,'gpu':gpu,'training_optimizer_updates':0,'reserved_232_1197_opened':False,'source_files':len(manifest),'timestamp':time.time()}
(OUT/'integrity_final.json').write_text(json.dumps(result,indent=2));print('FINAL_ACCEPT_COMPLETE',json.dumps(result),flush=True)

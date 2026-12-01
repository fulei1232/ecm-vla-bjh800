import hashlib,json,subprocess,time
from pathlib import Path
from settings import *
from resource_guard import occupants

def main():
 states={s:json.loads((R/f'{s}_state.json').read_text()) for s in ['prepare','train_count','evaluate_count','closed_count']}
 assert all(s['completed'] for s in states.values())
 hashes=json.loads((OLD/'source_hashes_before_closed_loop.json').read_text());changed=[p for p,h in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h];assert not changed
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
 deadline=time.monotonic()+30
 while not apps.strip() and time.monotonic()<deadline:
  time.sleep(1);apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
 ids=occupants();assert len(ids)==1 and len(set(x.split(',')[0] for x in apps.splitlines()))==1,(ids,apps)
 params=json.loads((R/'preflight.json').read_text())['actor_parameter_hash'];assert json.loads((R/'first4_parity.json').read_text())['actor_parameter_hash']==params
 resource={'protected_original_files_unchanged':len(hashes),'changed_original_files':changed,'occupier_container_pid':ids[0],'nvidia_gpu_snapshot':gpu,'nvidia_process_snapshot':apps,'states':states}
 (R/'final_resource_audit.json').write_text(json.dumps(resource,indent=2))
 files=['preflight','dataset_manifest','count_training_protocol','count_training_preflight','count_training_complete','count_training_curves','count_validation','selected_count','count_offline_gate','count_failure_diagnosis','first4_parity','closed_loop_results','executed_command_audit','count_stage_gate','final_resource_audit']
 result={name:json.loads((R/f'{name}.json').read_text()) for name in files}
 result['count_checkpoint_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((R/'count_checkpoints').glob('*.pt'))}
 result['remote_run']=str(R);result['limitations']=['Only three training layouts; held-out expert layouts were used in prior project diagnostics, not pristine project-wide test data.','Closed loop is six policy seeds on the original single layout; no physical history perturbation or new-layout execution claims.','Independent reader only; no memory-conditioned decision adapter was trained because count gates failed.','Readout-history interventions do not prove the actor follows count; fixed input hybrid probes do not isolate training causes.']
 (R/'experiment_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(resource),flush=True)
if __name__=='__main__':main()

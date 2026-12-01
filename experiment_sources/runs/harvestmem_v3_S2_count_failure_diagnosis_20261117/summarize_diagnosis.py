"""Summarize recorded failures and fixed-weight diagnostics; no model execution."""
import collections,datetime,hashlib,json,subprocess
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent;OLD=R.parent/'harvestmem_v3_S2_count_semantic_20261116'
def read(p):return json.loads(p.read_text())

def main():
    state=read(R/'diagnosis_state.json');assert state['completed'] and not state['training_allowed']
    probes={a:read(R/f'factor_probes_{a}.json') for a in ['frozen','control','count_aux']}
    replays={p.parent.name:read(p) for p in sorted((R/'replays').glob('*/replay_audit.json'))}
    repeats=[]
    for mode,seed in [('normal',87),('normal',207),('normal',1197),('density',87),('density',207)]:
        p=OLD/f'closed_loop/count_aux/{mode}/seed{seed}'
        logs=list(map(json.loads,(p/'filter_trace.jsonl').read_text().splitlines()))
        tr=list(map(json.loads,(p/'trace.jsonl').read_text().splitlines()))
        acts=list(map(json.loads,(p/'actions.jsonl').read_text().splitlines()))
        histogram=collections.Counter()
        for x in logs:
            if x['memory_audit']['current_step']>=78:
                index=next((i for i,v in enumerate(x['predicted_actions']) if v[7]<0),None)
                histogram['none' if index is None else str(index+1)]+=1
        repeats.append({'mode':mode,'seed':seed,'queries_from_step78':sum(histogram.values()),
                        'first_predicted_close_action_number_1based':dict(histogram),
                        'executed_close_commands':sum(x['action'][7]<0 for x in acts),
                        'grasped_frames':sum(x['grasped'] for x in tr),
                        'minimum_hanging_distance_m':min(x['fruit_distance'] for x in tr)})
    saved_hashes=read(OLD/'source_hashes_before_closed_loop.json')
    changes=[p for p,h in saved_hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    assert not changes,changes
    protected={'files':len(saved_hashes),'changes':changes}
    occupiers=[];workers=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().decode(errors='replace').strip('\0').split('\0')
        except OSError:continue
        if '/workspace/gpu_occupy.py' in args:occupiers.append({'container_pid':int(p.parent.name),'argv':args})
        if any(str(R/f'{x}.py') in args for x in ['run_diagnosis','replay_records','probe_factors']):workers.append(int(p.parent.name))
    assert len(occupiers)==1 and not workers,(occupiers,workers)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
    assert len(apps.strip().splitlines())==4 and len({x.split(',')[0] for x in apps.strip().splitlines()})==1,apps
    result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run_directory':str(R),'diagnosis_state':state,
            'original_experiment_intact':protected,'replay_audits':replays,'factor_probes':probes,
            'gradient_decomposition':read(R/'gradient_decomposition.json'),'receding_horizon_close_deferral':repeats,
            'resource_restoration':{'occupiers':occupiers,'diagnostic_workers':workers,'gpu_snapshot':gpu,'compute_snapshot':apps,'four_cards_restored':True},
            'limits':['Fixed-weight input interventions do not isolate training-time causal effects.','The experimental training arm also changed canonical paired-current observations.',
                      'Gradient ratios use checkpoint399, five expert points times two histories and one flow noise seed; not Adam update ratios or a training-trajectory attribution.',
                      'Counterfactual actions were not executed; immediate closing at a failed state does not establish successful grasp recovery.',
                      'No new training, scene changes, stopping-rule changes or newly generated policy rollouts.']}
    (R/'diagnosis_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({'replayed_frames':sum(x['frames'] for x in replays.values()),'exact_input_hash_checks':sum(len(x['query_hash_checks']) for x in replays.values()),
                      'factor_forwards':sum(len(x['rows']) for x in probes.values()),'native_action_reproductions':sum(len(x['reproduction']) for x in probes.values()),
                      'max_native_action_error':max(y['first4_max_action_error_rad'] for x in probes.values() for y in x['reproduction']),
                      'deferred_queries':sum(x['queries_from_step78'] for x in repeats),'occupiers':occupiers}),flush=True)

if __name__=='__main__':main()

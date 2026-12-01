"""Summarize actual trajectories, retaining failures and diagnostic interventions."""
import hashlib
import json
from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_state_aug_20261116'

def metrics(folder):
    result=json.loads((folder/'result.json').read_text())
    rows=[json.loads(l) for l in (folder/'trace.jsonl').read_text().splitlines()]
    after=[x for x in rows if x['n_in_basket']==2]
    def first(n):return next((x['timestep'] for x in rows if x['n_in_basket']>=n),None)
    robot_picked=max(sum(f['attached'] and f['present'] and not f['wind_detached'] for f in x['fruits']) for x in rows)
    return {**{k:result.get(k) for k in ('outcome','reason','steps','n_in_basket','error')},
            'first_basket_step':first(1),'second_basket_step':first(2),'max_robot_picked':robot_picked,
            'max_finish_streak_after_second':max((x['finish_streak'] for x in after),default=0),
            'max_rest_error_last40_rad':max(x['rest_error_rad'] for x in rows[-40:]),
            'max_speed_last40_rad_s':max(x['speed_rad_s'] for x in rows[-40:]),
            'pose_violations_first80_after_second':sum(x['rest_error_rad']>.05 for x in after[:80]),
            'no_planner_or_forced_stop':result.get('planner_calls')==0 and result.get('enforce_stop') is False,
            'result_path':str(folder/'result.json')}

def main():
    output={'stages':{},'training_spec':json.loads((RUN/'spec.json').read_text()),
            'fit_state':json.loads((RUN/'fit_state.json').read_text())}
    for stage in ('after',):
        rows={p.name:metrics(p) for p in sorted((RUN/stage).glob('seed*'))}
        output['stages'][stage]={'trials':len(rows),'successes':sum(x['outcome']=='success' for x in rows.values()),'rows':rows}
    output['protected_files_unchanged']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
        for p,h in json.loads((RUN/'source_hashes.json').read_text()).items()}
    assert all(output['protected_files_unchanged'].values())
    output['augmentation_manifest']=json.loads((RUN/'augmentation_manifest.json').read_text())
    output['worker_checks']=json.loads((RUN/'contract_regression.json').read_text())
    output['state_sensitivity']=json.loads((RUN/'state_sensitivity.json').read_text())
    output['state_range_change']=json.loads((ROOT/'runs/harvestmem_v3_S2_count_state_20261116/state_range_change.json').read_text())
    checkpoint=RUN/'ckpt/mme_vla_suite/k0_count_state_aug/239'
    output['model_input']=json.loads((checkpoint.parent/'model_input_config.json').read_text())
    output['checkpoint_norm_matches_training']=json.loads((checkpoint/'assets/robomme/norm_stats.json').read_text())==json.loads((Path(output['training_spec']['assets_dir'])/'robomme/norm_stats.json').read_text())
    assert output['checkpoint_norm_matches_training'] and output['model_input']=={'discrete_state_input':True,'max_token_len':128}
    assert output['stages']['after']['trials']==20
    output['servers_state_enabled']=all("Checkpoint model input: {'discrete_state_input': True, 'max_token_len': 128}" in (RUN/'after'/f'lane{gpu}'/'server.log').read_text() for gpu in range(4))
    assert output['servers_state_enabled']
    (RUN/'final_metrics.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in output['stages'].items()}))

if __name__=='__main__':main()

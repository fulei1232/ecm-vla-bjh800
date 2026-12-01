"""Extract stage timing from complete rollouts; do not count handoffs as success."""
import json
import math
from pathlib import Path
import re

RUN=Path('/media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_S2_count_single_balanced_20261116')


def rollout_metrics(result,trace):
    assert trace[0]['timestep']==0 and trace[-1]['timestep']==result['steps']
    assert all(b['timestep']==a['timestep']+1 for a,b in zip(trace,trace[1:]))
    assert trace[-1]['n_in_basket']==result['n_in_basket']
    origin=trace[30]['tcp_pos']
    departure=next((x['timestep'] for x in trace[30:] if math.dist(origin,x['tcp_pos'])>=.05),None)
    picked=lambda x:sum(f['attached'] and f['present'] and not f['wind_detached'] for f in x['fruits'])
    return {'first_departure_5cm_step':departure,
            'first_basket_step':next((x['timestep'] for x in trace if x['n_in_basket']>=1),None),
            'second_basket_step':next((x['timestep'] for x in trace if x['n_in_basket']>=2),None),
            'max_robot_picked':max(picked(x) for x in trace),
            'max_tcp_displacement_m':max(math.dist(origin,x['tcp_pos']) for x in trace[30:]),
            'premature_finish':result.get('reason')=='finish_signal' and result['n_in_basket']<result['N']}


def main():
    summary=json.loads((RUN/'validation_summary.json').read_text())
    for row in summary['rows']:
        folder=Path(row['result']).parent
        result=json.loads((folder/'result.json').read_text())
        trace=[json.loads(x) for x in (folder/'trace.jsonl').read_text().splitlines()]
        row.update(rollout_metrics(result,trace))
        phase_path=folder.parent/'phase_probe.json'
        if phase_path.exists():
            rows=json.loads(phase_path.read_text())['records']
            row['phase_metrics']=[{k:v for k,v in r.items() if k not in ('prediction','expert','state')} for r in rows]
    summary['spec']=json.loads((RUN/'spec.json').read_text())
    summary['sampling']={k:v for k,v in json.loads((RUN/'dataset/meta/build.json').read_text()).items() if k!='source_rows'}
    summary['runtime']=json.loads((RUN/'state.json').read_text())
    summary['scene_parity']=json.loads((RUN/'scene_parity.json').read_text())
    paired_inputs=[]
    keys=('observation','rng','selected_step','exec_start_idx','history_inputs')
    for i in range(5):
        audits=[json.loads((RUN/'evaluation'/label/'inference_audit'/f'infer_{i:03d}.json').read_text())
                for label in ('trained_seed7','baseline_seed7')]
        mismatched=[k for k in keys if audits[0][k]!=audits[1][k]]
        paired_inputs.append({'probe_index':i,'timestep':audits[0]['selected_step'],
                              'mismatched_input_fields':mismatched})
    summary['paired_probe_input_audit']=paired_inputs
    summary['losses']=[{'step':int(m[0]),'loss':float(m[1])} for m in re.findall(r'Step (\d+):[^\n]*?\bloss=([0-9.]+)',(RUN/'logs/train.log').read_text())]
    (RUN/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

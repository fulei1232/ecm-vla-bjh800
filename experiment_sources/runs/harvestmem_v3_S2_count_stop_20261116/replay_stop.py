"""Replay policy actions; exact-rest intervention is diagnostic, never policy success."""
import argparse
import json
from pathlib import Path
import numpy as np
from observe_eval import evaluation

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stop_20261116'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rest-from', type=int)
    a=p.parse_args()
    label=f'replay_seed{a.seed}' + (f'_rest{a.rest_from}' if a.rest_from else '')
    out=RUN/label
    source=ROOT/f'runs/harvestmem_v3_S2_count_actual_history_20261116/evaluation/trained_seed{a.seed}/closed_loop'
    actions={r['step']:np.asarray(r['action']) for r in map(json.loads,(source/'actions.jsonl').read_text().splitlines())}
    expected=list(map(json.loads,(source/'trace.jsonl').read_text().splitlines()))
    ep=evaluation.Episode('count',0,'k0',out,split='train',seed=4100000)
    ep.enforce_stop=False
    errors=[]
    try:
        _,_,state=ep.reset()
        rest=np.r_[np.asarray(ep.u.agent.keyframes['rest'].qpos[:7]),1.]
        for t in range(600):
            intervene=a.rest_from is not None and t>=a.rest_from
            action=rest if intervene or t<30 else actions[t]
            _,_,state,done,_,clip=ep.step(action,guard=t>=30)
            ep.write_action(action,'exact_rest_diagnostic' if intervene else 'recorded_policy',step=t,**clip)
            if not intervene:
                errors.append(float(np.linalg.norm(np.asarray(ep._current_tcp())-expected[t+1]['tcp_pos'])))
            if done:break
        result={'label':label,'intervention':a.rest_from is not None,'outcome':ep.last_outcome,
                'reason':ep.last_info.get('v2_reason'),'steps':int(ep.u.control_steps),
                'n_in_basket':int(ep.u.in_basket().sum()),'prefix_tcp_max_error_m':max(errors),
                'rest_qpos':rest[:7].tolist(),'finish_streak':int(ep.u.finish_streak)}
        assert max(errors)<1e-4, result
        (out/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    finally:ep.close()

if __name__=='__main__':main()

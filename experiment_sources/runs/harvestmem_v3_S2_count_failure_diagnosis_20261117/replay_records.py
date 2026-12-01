"""Reconstruct recorded trajectories only; never query a policy or optimize parameters."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from eval_episode import make_env, _front_wrist_state, _instruction_selfcheck, GUARD
from memory_management.fruit_rescue_platform import guard_v2

OLD=Path('/media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_S2_count_semantic_20261116')
R=Path(__file__).resolve().parent
CASES={'early37':('count_aux',37,226), 'approach87':('count_aux',87,218),
       'reference87':('frozen',87,330), 'success7':('count_aux',7,346)}

def main():
    p=argparse.ArgumentParser();p.add_argument('case',choices=CASES);a=p.parse_args()
    arm,seed,end=CASES[a.case];source=OLD/f'closed_loop/{arm}/normal/seed{seed}'
    logs=[json.loads(x) for x in (source/'filter_trace.jsonl').read_text().splitlines()]
    trace={x['timestep']:x for x in map(json.loads,(source/'trace.jsonl').read_text().splitlines())}
    commands=np.asarray([v for x in logs for v in x['executed_actions']],dtype=np.float32)
    _instruction_selfcheck();env,_=make_env('count');obs,_=env.reset(seed=4100000);u=env.unwrapped
    front,wrist,state=_front_wrist_state(u,obs);hold=np.r_[state[:7],1.].astype(np.float32)
    images=[];wrists=[];states=[];checks=[];q_error=0.;tcp_error=0.
    by_query={x['memory_audit']['current_step']:x for x in logs}
    try:
        for t in range(end+1):
            images.append(front.copy());wrists.append(wrist.copy());states.append(state.copy())
            q_error=max(q_error,float(abs(state[:7]-np.asarray(trace[t]['joint_qpos'])).max()))
            tcp_error=max(tcp_error,float(abs(u.agent.tcp_pose.p[0].cpu().numpy()-np.asarray(trace[t]['tcp_pos'])).max()))
            assert int(u.in_basket().sum())==trace[t]['n_in_basket']
            if t in by_query:
                sha=hashlib.sha256(front.tobytes()+wrist.tobytes()+state.tobytes()).hexdigest()
                checks.append({'t':t,'input_hash_matches':sha==by_query[t]['memory_audit']['current_input_sha256']})
            if t==end:break
            action=hold if t<30 else guard_v2(commands[t-30],u.agent.robot.get_qpos()[0].cpu().numpy(),GUARD)[0].astype(np.float32)
            obs,*_=env.step(action);front,wrist,state=_front_wrist_state(u,obs)
    finally:env.close()
    out=R/'replays'/a.case;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'observations.npz',image=np.asarray(images),wrist_image=np.asarray(wrists),state=np.asarray(states))
    result={'source':str(source),'case':a.case,'original_arm':arm,'policy_seed':seed,'frames':len(images),
            'max_joint_error_rad':q_error,'max_tcp_error_m':tcp_error,'query_hash_checks':checks,
            'all_query_hashes_identical':all(x['input_hash_matches'] for x in checks),'no_policy_queries':True,'no_training':True}
    (out/'replay_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    assert q_error<1e-6 and tcp_error<1e-6,result
    assert result['all_query_hashes_identical'], 'Rendered observations differ; do not silently treat approximate replay as exact.'

if __name__=='__main__':main()

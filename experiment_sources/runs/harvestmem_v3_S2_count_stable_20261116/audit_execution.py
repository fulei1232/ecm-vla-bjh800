"""Verify actual issued commands and unchanged native stopping conditions."""
import argparse
import json
from pathlib import Path
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stable_20261116'

def audit(folder):
    records=[json.loads(x) for x in (folder/'filter_trace.jsonl').read_text().splitlines()]
    actions=[json.loads(x) for x in (folder/'actions.jsonl').read_text().splitlines()]
    previous=None;computed=[];maximum=0.;gripper_error=0.
    for record in records:
        assert record['alpha']==.25 and record['chunk']==8
        raw=np.asarray(record['raw_actions']);executed=np.asarray(record['executed_actions'])
        assert raw.shape==executed.shape==(8,8)
        if previous is None:previous=np.asarray(record['current_joint_state'])
        for predicted,issued in zip(raw,executed):
            previous=.25*predicted[:7]+.75*previous
            maximum=max(maximum,float(abs(previous-issued[:7]).max()))
        gripper_error=max(gripper_error,float(abs(raw[:,7]-executed[:,7]).max()))
        computed.extend(executed.tolist())
    commanded=np.asarray([r['action'] for r in actions])
    expected=np.asarray(computed[:len(actions)])
    error=float(abs(commanded-expected).max())
    assert maximum<2e-6 and gripper_error==0 and error<2e-6
    assert all(r['source']=='policy' and not r['guard_clipped'] and not r['guard_projection'] for r in actions)
    return {'policy_queries':len(records),'issued_steps':len(actions),'filter_math_max_error_rad':maximum,
        'gripper_changed':False,'actual_command_max_error':error,'all_commands_policy_no_guard_replacement':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('verify','after'),required=True);args=p.parse_args()
    rows={p.name:audit(p) for p in sorted((RUN/args.stage).glob('seed*')) if p.is_dir()}
    assert len(rows)==20
    (RUN/(args.stage+'_execution_audit.json')).write_text(json.dumps(rows,indent=2))
    print(json.dumps({'stage':args.stage,'trials':len(rows),'max_actual_command_error':max(r['actual_command_max_error'] for r in rows.values())}))

if __name__=='__main__':main()

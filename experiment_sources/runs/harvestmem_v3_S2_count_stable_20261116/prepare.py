import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stable_20261116'
CONTROL=ROOT/'runs/harvestmem_v3_S2_count_control_20261116'
ABS=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116'

def main():
    result=json.loads((CONTROL/'comparison_summary.json').read_text())['fixed_chunk8_smooth025']
    assert result['successes']==result['trials']==6
    assert json.loads((CONTROL/'comparison_state.json').read_text())['completed']
    watched=json.loads((CONTROL/'source_hashes.json').read_text())
    checks={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in watched.items()}
    assert all(checks.values())
    (RUN/'pre_promotion_source_audit.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'matches':checks},indent=2))
    serve=ROOT/'scripts/overnight_r12/serve.py'
    assert serve.read_text()==(RUN/'serve.py.before').read_text()
    serve.write_text((RUN/'serve.py.after').read_text())
    checkpoint=ABS/'ckpt/mme_vla_suite/k0_count_absolute/399'
    settings={'action_sampling.json':{'noise':'per_episode'},'execution_config.json':{'chunk':8,'joint_alpha':.25}}
    for name,value in settings.items():
        path=checkpoint.parent/name
        assert not path.exists(),path
        path.write_text(json.dumps(value,indent=2))
    server=serve.read_text()
    server=server.replace("    p.add_argument('--checkpoint', required=True)","    p.add_argument('--checkpoint', required=True)\n    p.add_argument('--seed',type=int,default=7)")
    server=server.replace('            result = original_reset()',"            seed_file=a.context.with_suffix('.seed.json')\n            if seed_file.exists(): policy._seed=int(json.loads(seed_file.read_text())['seed'])\n            result = original_reset()")
    server=server.replace('entry.Args(seed=7,','entry.Args(seed=a.seed,')
    compile(server,'serve_seeded.py','exec');(RUN/'serve_seeded.py').write_text(server)
    for name in ('spec.json','normalization_change.json','contract_regression.json','serving_contract_regression.json'):
        (RUN/name).write_bytes((ABS/name).read_bytes())
    heldout=json.loads((ABS/'holdout_predeclared.json').read_text())
    predeclared={'verify_policy_seeds':[7,17,37,47,57,67,77,87,97,107,117,127,137,147,157,167,177,187,197,207],
        'after_policy_seeds':heldout['policy_seeds'],'original_holdout_declaration':heldout,
        'checkpoint':str(checkpoint),'scene_seed':4100000,'noise':'per_episode','chunk':8,'joint_alpha':.25,
        'no_new_training':True,'scene_or_ending_changed':False}
    (RUN/'predeclared.json').write_text(json.dumps(predeclared,indent=2))
    files=list(watched)+[str(RUN/name) for name in ('serve_seeded.py','predeclared.json','validate.py','observe_configured.py','command_smoother.py')]
    files += [str(checkpoint.parent/name) for name in settings]
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps(predeclared),flush=True)

if __name__=='__main__':main()

import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_S2_count_stable_v2_20261116'
OLD=ROOT/'runs/harvestmem_v3_S2_count_stable_20261116'
ABS=ROOT/'runs/harvestmem_v3_S2_count_absolute_20261116'

def main():
    assert json.loads((OLD/'verify_state.json').read_text())['completed']
    summary=json.loads((OLD/'verify_summary.json').read_text())
    assert summary['successes']==19 and summary['trials']==20
    watched=json.loads((OLD/'source_hashes.json').read_text())
    checks={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in watched.items()}
    assert all(checks.values())
    (RUN/'pre_change_source_audit.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'matches':checks},indent=2))
    checkpoint=ABS/'ckpt/mme_vla_suite/k0_count_absolute/399'
    execution=checkpoint.parent/'execution_config.json'
    assert json.loads(execution.read_text())=={'chunk':8,'joint_alpha':.25}
    (RUN/'execution_config.before.json').write_bytes(execution.read_bytes())
    execution.write_text(json.dumps({'chunk':4,'joint_alpha':.5},indent=2))
    for name in ('serve_seeded.py','spec.json','normalization_change.json','contract_regression.json','serving_contract_regression.json'):
        (RUN/name).write_bytes((OLD/name).read_bytes())
    declared=json.loads((OLD/'predeclared.json').read_text())
    declared.update(chunk=4,joint_alpha=.5,reason='Reduce control lag after one grasp/drop failure with chunk8 alpha0.25; maintain stop stability through more frequent feedback.')
    (RUN/'predeclared.json').write_text(json.dumps(declared,indent=2))
    files=list(watched)+[str(RUN/name) for name in ('serve_seeded.py','predeclared.json','validate.py','observe_configured.py','command_smoother.py')]
    (RUN/'source_hashes.json').write_text(json.dumps({p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps({'chunk':4,'joint_alpha':.5,'checkpoint':str(checkpoint)}))

if __name__=='__main__':main()

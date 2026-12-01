from common import *
import shutil

p = json.loads((PRIOR / 'protocol.json').read_text())
initial = PRIOR / 'checkpoints/recovery_400.npz'
study = ROOT / 'runs/harvestmem_v3_N10_joint917918_20261118'
rest = json.loads((study / '917_16/branches.json').read_text())['rest']
assert len(rest) == 7 and rest == json.loads((study / '918_16/branches.json').read_text())['rest']
assert not (RUN / 'protocol.json').exists()
initial_sha = sha(initial)
assert initial_sha == '20496b472824388f92a648c621e197272ada6a87b304ff91add5f421ad46fdd4'
for name in ['logs','results','checkpoints','evals']:
    (RUN / name).mkdir()
spec = {key:p[key] for key in ['train','holdout','base_hash','decision_spec','stages','seeds','peak_lr','batch','seed']}
spec.update(initial_checkpoint=str(initial), initial_sha256=initial_sha, arms=['control','feedback'], rest=rest,
    treatment='Both arms append 400 updates from recovery_400, same prior recovery schedule and bank, RNGs, 16-example batches and loss. Both add a zero-initialized 7x64 bias-free projection into L1 hidden preactivation. Only treatment receives (q-current minus fixed robot rest)/0.05; control sees zeros. Output active only in original decision gate.',
    gate='Evaluate all 8 train anchors per seed 7,37 for each arm. Only an arm with strict 8/8 in both seeds qualifies for the existing 12 holdout anchors. k9 on physical 9 requires next fruit actually delivered. Physical 10/k9 only tests continue semantics. No threshold changes.')
write_json(RUN/'protocol.json',spec)
(RUN/'samples').symlink_to(PRIOR/'samples',target_is_directory=True)
shutil.copyfile(PRIOR/'protected.json',RUN/'protected.json')

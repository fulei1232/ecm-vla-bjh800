from common import *
import shutil
p=json.loads((CONTROL/'protocol.json').read_text())
ref=CONTROL/'results/control_400_training.json'
stats=json.loads(ref.read_text())
s={k:p[k] for k in ('train','holdout','base_hash','decision_spec','stages','rest','seeds','peak_lr','batch','seed','initial_checkpoint','initial_sha256','gate')}
assert stats['initial_sha256']==sha(s['initial_checkpoint'])==s['initial_sha256']
assert s['seeds']==[7,37] and s['stages']==[{'total':400,'updates':400}] and len(s['train'])==8 and len(s['holdout'])==12
assert sha(CONTROL/'checkpoints/control_400.npz')==stats['checkpoint_sha256']
assert not (RUN/'protocol.json').exists()
s.update(arms=['l2'],control_source=str(CONTROL),control_training_sha256=sha(ref),
    control_eval_sha256=sha(CONTROL/'evals/control_400_train_gate/summary.json'),control_checkpoint_sha256=stats['checkpoint_sha256'],
    extra_trainable=116505600,total_trainable=116574624,treatment='Original L1 count and gate inputs. Train L1 plus full-rank kernels and biases of 37 original action-expert adaRMS projections. Decision-off calls use the pristine K0. Same ordered recovery batches, optimizer, noise, update count and evaluation as archived L1 control.')
for sub in ('logs','results','checkpoints','evals'):(RUN/sub).mkdir()
(RUN/'samples').symlink_to(PRIOR/'samples',target_is_directory=True)
shutil.copyfile(PRIOR/'protected.json',RUN/'protected.json')
write_json(RUN/'protocol.json',s)

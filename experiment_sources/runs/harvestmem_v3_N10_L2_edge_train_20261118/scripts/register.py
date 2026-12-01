from common import *
import shutil
p=json.loads((PREV_L2/'protocol.json').read_text())
initial=PREV_L2/'checkpoints/l2_400.npz'
assert sha(initial)=='f4ade75d4d604a87c80c3eba0d723f728827eb745f3ac16b1b92673866212e9b'
spec={k:p[k] for k in ('train','holdout','base_hash','decision_spec','rest','seeds','stages','peak_lr','batch','seed','gate')}
spec.update(initial_checkpoint=str(initial),initial_sha256=sha(initial),arms=['control','edge'],
    treatment='400 extra updates each, one continue+stop per anchor per update. Control repeats prior full/recovery schedule. Edge replaces half target stop slots (907,917,918) with 100 hold and 100 gentle per anchor; remaining 200 full expert slots unchanged. Data/actions/input/weights/lr otherwise same. Original k9 examples preserved.',
    teacher='Hold all seven measured joints when native eligible. Gentle interpolate toward fixed rest with max per-joint target step 0.001 rad, then hold. Both run to native40 and assert no loss of any preexisting positive streak. Same deployment input; no oracle actions at evaluation.',cases=[])
for event,seed,offset,hold in [(907,7,32,True),(907,7,64,True),(917,7,32,True),(917,7,48,True),(917,37,64,True),(917,37,80,True),(918,7,16,True),(918,7,32,False),(918,37,32,True),(918,37,48,True)]:
    spec['cases'].append(dict(event=event,seed=seed,offset=offset,modes=['hold','gentle'] if hold else ['gentle']))
assert not (RUN/'protocol.json').exists()
for n in ('logs','results','checkpoints','samples','teachers','evals'):(RUN/n).mkdir()
write_json(RUN/'protocol.json',spec)
shutil.copyfile(PRIOR/'protected.json',RUN/'protected.json')

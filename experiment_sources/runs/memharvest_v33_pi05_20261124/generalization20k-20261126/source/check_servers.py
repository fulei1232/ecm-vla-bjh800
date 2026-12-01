from pathlib import Path
import fcntl
import json
import numpy as np
from PIL import Image
from pi05_policy import Pi05PolicyClient, resized_environment, encode_state
from scan import REST

out=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/generalization20k-20261126/dynamic')
src=out/'Apple_001-000mm'
rgb=resized_environment(np.array(Image.open(src/'initial-isolated.png')))
wrist=np.array(Image.open(src/'initial-wrist.png'))
state=encode_state(np.array(REST),.04)
clients=[Pi05PolicyClient('http://127.0.0.1:'+str(port)) for port in (23850,23853)]
health=[c.health() for c in clients]
assert health[0]==health[1] and health[0]['checkpoint'].endswith('/20000')
with (out/'policy.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    a=clients[0].predict(rgb,wrist,state,skill='S',seed=62000000500)
b=clients[1].predict(rgb,wrist,state,skill='S',seed=62000000500)
delta=float(np.max(np.abs(a-b)))
assert np.allclose(a,b,rtol=0,atol=1e-6),delta
(out/'server-equivalence.json').write_text(json.dumps(dict(health=health,max_abs_action_difference=delta),indent=2)+'\n')
print('Both 20k servers agree; max action difference',delta)

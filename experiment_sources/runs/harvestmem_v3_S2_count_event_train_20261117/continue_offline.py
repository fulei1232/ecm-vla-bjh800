import json,subprocess,time
from settings import *

def main():
 deadline=time.monotonic()+3600
 while True:
  state=json.loads((R/'train_event_state.json').read_text())
  if 'ended_utc' in state:break
  assert time.monotonic()<deadline;time.sleep(2)
 assert state['completed'],state
 with (R/'evaluate_event_guard.log').open('w') as log:subprocess.run(['python3','-u',str(R/'resource_guard.py'),'evaluate_event'],stdout=log,stderr=subprocess.STDOUT,check=True)
 gate=json.loads((R/'offline_gate.json').read_text())
 if gate['passed']:
  with (R/'closed_event_guard.log').open('w') as log:subprocess.run(['python3','-u',str(R/'resource_guard.py'),'closed_event'],stdout=log,stderr=subprocess.STDOUT,check=True)
 else:
  (R/'closed_not_run.json').write_text(json.dumps({'not_run':True,'reason':'User requires offline pass before closed loop; fixed offline gates failed. No actor or decision adapter was changed.','offline_gate':gate},indent=2))
 (R/'pipeline_complete.json').write_text(json.dumps({'completed':True,'offline_passed':gate['passed'],'closed_loop_run':gate['passed']},indent=2));print('pipeline_complete',gate['passed'],flush=True)
if __name__=='__main__':main()

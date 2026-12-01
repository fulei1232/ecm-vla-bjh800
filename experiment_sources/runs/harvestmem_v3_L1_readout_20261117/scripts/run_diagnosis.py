import json,time,subprocess,sys
from pathlib import Path
r=Path(__file__).resolve().parents[1]
while True:
    phase=json.loads((r/'prediction_status.json').read_text())['phase']
    if phase=='predictions_complete':break
    if phase=='failed':raise RuntimeError('prediction failure')
    time.sleep(2)
rc=subprocess.call([sys.executable,'-u',str(r/'scripts/diagnose_fit.py')],cwd='/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning')
(r/'diagnosis_status.json').write_text(json.dumps({'exit_code':rc,'complete':rc==0,'time':time.time()}))
sys.exit(rc)

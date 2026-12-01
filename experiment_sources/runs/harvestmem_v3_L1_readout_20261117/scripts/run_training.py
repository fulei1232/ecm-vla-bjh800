import json,subprocess,sys,time
from pathlib import Path
r=Path(__file__).resolve().parents[1]
for arm in ['mixed_N','single_N10']:
    with (r/'logs'/f'{arm}_train.log').open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',str(r/'scripts/train.py'),'--arm',arm],cwd='/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning',stdout=log,stderr=subprocess.STDOUT)
        (r/'training_status.json').write_text(json.dumps(dict(phase='training',arm=arm,pid=p.pid,started=time.time())))
        rc=p.wait()
    if rc:
        (r/'training_status.json').write_text(json.dumps(dict(phase='failed',arm=arm,exit_code=rc,time=time.time())))
        sys.exit(rc)
(r/'training_status.json').write_text(json.dumps(dict(phase='both_training_complete',time=time.time())))

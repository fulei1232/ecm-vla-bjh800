from pathlib import Path
import json,time,os,subprocess,sys
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'scripts'))
from common import write_json
while True:
 d=json.loads((r/'status.json').read_text())
 if d['phase'] in ('complete','failed'):break
 time.sleep(3)
assert d['phase']=='failed' and all((r/'results'/f'{a}_400_training.json').exists() for a in ('control','edge')),d
assert "assert audits[0]['log'][0]['loss']==audits[1]['log'][0]['loss']" in (r/'logs/controller.log').read_text()
write_json(r/'first_comparison_status.json',d)
with (r/'logs/resumed.log').open('w') as f:
 result=subprocess.run([sys.executable,'-u',str(r/'verified_run.py')],env=dict(os.environ,PYTHONPATH=str(r/'scripts')),stdout=f,stderr=subprocess.STDOUT)
raise SystemExit(result.returncode)

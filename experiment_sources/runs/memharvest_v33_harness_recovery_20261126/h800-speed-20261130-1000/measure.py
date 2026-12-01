from pathlib import Path
import json,subprocess,time,datetime
root=Path(__file__).resolve().parent
meta=json.loads((root/'launch.json').read_text())
start=time.monotonic();events=[]
with (root/'benchmark.log').open('w',buffering=1) as log:
 proc=subprocess.Popen(meta['command'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 (root/'pid.json').write_text(json.dumps({'launcher_pid':proc.pid}))
 for line in proc.stdout:
  log.write(line)
  if line.startswith(('GPU_SELECTED','SERVICES_READY','EVALUATING workers started')):
   events.append({'event':line.strip(),'elapsed_s':round(time.monotonic()-start,3),'time':datetime.datetime.now().isoformat()})
   (root/'timing-events.json').write_text(json.dumps(events,indent=2))
 rc=proc.wait()
 result={'exit_code':rc,'total_s':round(time.monotonic()-start,3),'finished_at_beijing':datetime.datetime.now().isoformat(),'events':events}
 (root/'timing.json').write_text(json.dumps(result,indent=2))
 raise SystemExit(rc)

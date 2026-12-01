import json,os,subprocess,sys,time
from pathlib import Path
r=Path(__file__).resolve().parents[1]
shards=8
for arm in ['baseline','mixed_N','single_N10']:
    while not (r/f'{arm}_predictions.json').exists():
        status=json.loads((r/'prediction_status.json').read_text())
        if status['phase']=='failed':raise RuntimeError(status)
        time.sleep(2)
    children=[];logs=[]
    for shard in range(shards):
        log=(r/'logs'/f'{arm}_execute_{shard}.log').open('w');logs.append(log)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(1+shard%3),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'}
        child=subprocess.Popen([sys.executable,'-u',str(r/'scripts/execute.py'),'--arm',arm,'--shard',str(shard),'--shards',str(shards)],env=env,stdout=log,stderr=subprocess.STDOUT)
        children.append(child)
    (r/'execution_status.json').write_text(json.dumps(dict(phase='offline_cached_window_execution',arm=arm,pids=[p.pid for p in children],shards=shards,started=time.time())))
    while any(p.poll() is None for p in children):
        bad=[p for p in children if p.poll() not in (None,0)]
        if bad:
            for p in children:
                if p.poll() is None:p.terminate()
            for p in children:p.wait()
            (r/'execution_status.json').write_text(json.dumps(dict(phase='failed',arm=arm,exit_codes=[p.returncode for p in children],time=time.time())))
            sys.exit(1)
        time.sleep(2)
    for log in logs:log.close()
(r/'execution_status.json').write_text(json.dumps(dict(phase='execution_complete',time=time.time())))
rc=subprocess.call([sys.executable,str(r/'scripts/summarize.py')])
if rc:sys.exit(rc)

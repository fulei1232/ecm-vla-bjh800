import json
from pathlib import Path
import time
import urllib.request

root=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_interactive_feedback_20261127')
base='http://127.0.0.1:23861'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def state():
    return json.load(opener.open(base+'/api/state',timeout=10))
def wait_done(timeout):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        current=state()
        if current['phase'] in ('idle','finished','failed','unavailable'):
            assert current['error'] is None,current
            return current
        time.sleep(1)
    raise TimeoutError('UI did not finish')

wait_done(180)
results=[]
for scene,instruction in [('L1-A','只摘一个青果。'),('L1-B','只摘一个青果。'),('L1-A','只摘最大的一个。')]:
    request=urllib.request.Request(base+'/api/run',data=json.dumps(dict(scene=scene,instruction=instruction)).encode(),
                                   headers={'Content-Type':'application/json'})
    job=json.load(opener.open(request,timeout=10))['job']
    print('START',job,scene,instruction,flush=True)
    current=wait_done(600)
    result=json.load(opener.open(base+'/runs/'+job+'/result.json',timeout=10))
    summary=dict(job=job,scene=scene,instruction=instruction,report=result['report'],judge=result['judge'],
        ui_summary=result['ui_summary'],event_types=[e['type'] for trace in result['motion'] for e in trace['events']],
        diagnoses=[dict(valid=c.get('valid'),raw=c.get('raw'),error=c.get('error'),telemetry=c.get('telemetry'))
                   for c in result['vlm_calls'] if c.get('kind')=='diagnose_failure'])
    results.append(summary)
    (root/'live-checks.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    print('RESULT',json.dumps(summary,ensure_ascii=False),flush=True)

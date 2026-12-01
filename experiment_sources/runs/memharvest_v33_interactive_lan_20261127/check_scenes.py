import json
from pathlib import Path
import time
import urllib.request

base = 'http://10.108.2.94:23860'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def state():
    return json.load(opener.open(base+'/api/state',timeout=10))
initial = state()
assert initial['phase']=='idle'
results = []
for scene in initial['scenes'] + [initial['scenes'][0]]:
    start = time.monotonic()
    req = urllib.request.Request(base+'/api/scene',data=json.dumps(dict(scene=scene)).encode(),
        headers={'Content-Type':'application/json'})
    assert opener.open(req,timeout=10).status==202
    deadline = time.monotonic()+30
    while time.monotonic()<deadline:
        current = state()
        if current['phase']!='previewing':
            break
        time.sleep(.25)
    assert current['phase']=='idle' and current['error'] is None,current
    assert current['scene']==scene and current['viewer']['time']==0,current
    sizes = {name:len(opener.open(base+path,timeout=10).read()) for name,path in
             [('cameras','/api/preview.jpg'),('free_view','/api/view.jpg')]}
    assert min(sizes.values())>5000,sizes
    result=dict(scene=scene,seconds=round(time.monotonic()-start,3),**sizes)
    results.append(result)
    print(json.dumps(result),flush=True)
out = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_interactive_lan_20261127/scene-checks.json')
out.write_text(json.dumps(results,indent=2)+'\n')

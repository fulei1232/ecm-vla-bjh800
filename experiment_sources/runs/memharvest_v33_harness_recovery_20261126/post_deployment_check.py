from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

repo=Path('/media/fulei/fuleivla/ecm_vla')
root=repo/'runs/memharvest_v33_harness_recovery_20261126'
coll=repo/'runs/memharvest_v33_collection_v2_20261124'
os.environ.update(MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='5',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
for p in reversed([repo/'harvest_agent/v33',coll/'source',
                   repo/'cache/memharvest_v33/simulation/mujoco_orchard',
                   repo/'cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages']):
    sys.path.insert(0,str(p))
from vla_executor import VlaOrchardExecutor

scene=json.loads((coll/'scenes.json').read_text())['scenes'][0]
checks=[]
for enabled in (False,True):
    with VlaOrchardExecutor(repo,coll,scene,None,perceptor=object() if enabled else None) as ex:
        c=ex.recovery_config
        assert not c.adaptive_chunks
        assert c.detach==c.refresh==c.cautious_memory==enabled
        checks.append(dict(perceptor=enabled,config=asdict(c)))
(root/'production-constructor-check.json').write_text(json.dumps(checks,indent=2)+'\n')

profile=root/'fixed-chunk-v2-18'
audit=[]
for result in sorted((profile/'6000').glob('*/result.json')):
    row=json.loads(result.read_text())
    for trace in row['traces']:
        for event in trace['events']:
            if event['type']=='DETACH_CONFIRMED':
                frames=json.loads((result.parent/'trace.json').read_text())
                frame=min(frames,key=lambda f:abs(f['t']-event['sensor_time_s']))
                audit.append(dict(case=row['id'],time=event['sensor_time_s'],
                    actually_detached=not frame['fruit'][row['target']]['attached']))
assert len(audit)==2 and all(item['actually_detached'] for item in audit)
(profile/'detach-referee-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(root/'batch.json').write_text(json.dumps(dict(status='COMPLETED',
    profiles=['all-18','fixed-chunk-18-r2','fixed-chunk-v2-18'],selected='release',
    active_ui_pid=1729961),indent=2)+'\n')
print(json.dumps(dict(constructor_modes_passed=len(checks),detach_receipts_checked=audit)))

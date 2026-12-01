import json
from pathlib import Path
r=Path('/media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_N10_recovery_20261118')
read=lambda p:json.loads(p.read_text())
phase=read(r/'status.json')['phase']
print(phase,end=' ')
if phase.startswith('train_'):
    progress=r/'logs'/(phase.removeprefix('train_')+'_progress.json')
    if progress.exists():print('update',read(progress)[-1]['step'],end=' ')
if (r/'evals'/phase).is_dir():
    rows=[read(p) for p in (r/'evals'/phase/'cases').glob('*/result.json')]
    stop=[x for x in rows if x['input_k']==10]
    print('completed arms',len(rows),'stop',sum(x['strict_success'] for x in stop),'/',len(stop),end=' ')
print()
for p in sorted((r/'evals').glob('*/summary.json')):print(p.parent.name,read(p)['per_seed'])
if phase=='failed':
    for p in sorted((r/'logs').glob('*.log'))[-10:]:print(p.name,p.read_text().splitlines()[-4:])

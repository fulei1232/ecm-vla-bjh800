"""Archive compact experiment evidence; large tensors stay on the server."""
from pathlib import Path
import tarfile
run=Path(__file__).resolve().parent
root=run.parent.parent
stem='harvestmem_v3_N10_L2_coverage_20261118'
dest=root/'reports'/(stem+'_evidence.tar.gz')
with tarfile.open(dest,'w:gz') as archive:
    for p in sorted(run.rglob('*')):
        if p.is_file() and p.suffix in ('.json','.py','.log') and '__pycache__' not in p.parts:
            archive.add(p,arcname='run/'+str(p.relative_to(run)),recursive=False)
    for suffix in ('_report.txt','_metrics.json','.png'):
        p=root/'reports'/(stem+suffix)
        archive.add(p,arcname=p.name,recursive=False)
print(dest, dest.stat().st_size)

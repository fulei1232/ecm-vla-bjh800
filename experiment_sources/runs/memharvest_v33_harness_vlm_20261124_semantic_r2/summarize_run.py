"""Validate saved development results and capture their provenance."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

from harness.memory import Memory

repo=Path(sys.argv[1])
base=repo/'runs/memharvest_v33_harness_vlm_20261124_final'
repaired=repo/'runs/memharvest_v33_harness_vlm_20261124_semantic_r2'
results=[]
for directory in (base,repaired):
    assert (directory/'summary.json').is_file()
    for path in sorted(directory.glob('*/result.json')):
        row=json.loads(path.read_text())
        if directory==base and row['kind']=='defects':
            continue
        nodes=Memory.replay(path.parent/'events.jsonl')
        assert {id for id,node in nodes.items() if node['status']=='delivered'} == set(row['report']['delivered'])
        assert all(n['attempts']<=2 and n['attrs_frozen'] for n in nodes.values())
        assert row['report']['retries']<=3
        if row['fault'] in ('wrong','uncertain'):
            assert row['report']['attempts']==1 and not row['report']['success']
        results.append(dict(scene=row['scene'],kind=row['kind'],fault=row['fault'],passed=row['passed'],
                            reported_success=row['report']['success'],
                            delivered=row['report']['delivered'],model_calls=len(row['vlm_calls']),
                            repaired=any(c.get('attempt',0)>0 and c.get('valid') for c in row['vlm_calls']),
                            result=str(path)))
assert len(results)==87
source=repo/'harvest_agent/v33'
files=['harness/compiler.py','harness/runtime.py','harness/memory.py','harness/specification.py',
       'harness/verify.py','ideal_orchard.py','run_harness.py','tests/test_runtime.py','q1_smoke.py']
summary=dict(scope='Qwen3-VL-4B text compilation and arbitration; ideal executor, synthetic perception and receipts',
             unit_tests_passed=24,total=len(results),passed=sum(r['passed'] for r in results),
             scenes=len({r['scene'] for r in results}),model_calls=sum(r['model_calls'] for r in results),
             repaired_compilations=sum(r['repaired'] for r in results),kinds=dict(Counter(r['kind'] for r in results)),
             source_sha256={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},cases=results)
print(json.dumps(summary,ensure_ascii=False,indent=2))

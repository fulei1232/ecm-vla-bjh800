from concurrent.futures import ThreadPoolExecutor
import json
from validate import ROOT,RUN,lane
seeds=[7,17,37,47,57,67,77,87,97,107,117,127,137,147,157,167,177,187,197,207]
checkpoint=ROOT/'runs/harvestmem_v3_S2_count_single_balanced_20261116/ckpt/mme_vla_suite/k0_count_balanced/399'
(RUN/'holdout_predeclared.json').write_text(json.dumps({'seeds':seeds,'checkpoint':str(checkpoint),'action_chunk':8},indent=2))
with ThreadPoolExecutor(max_workers=4) as pool:
 futures=[pool.submit(lane,'holdout_old_chunk8',checkpoint,seeds[g::4],g,8) for g in range(4)]
 rows=[r for f in futures for r in f.result()]
summary={'rows':rows,'successes':sum(r['outcome']=='success' for r in rows),'trials':len(rows)}
(RUN/'holdout_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)

from concurrent.futures import ThreadPoolExecutor
import json
from validate import ROOT,RUN,lane
seeds=[7,17,37,47,57,67]
new=RUN/'ckpt/mme_vla_suite/k0_count_stop/239'
old=ROOT/'runs/harvestmem_v3_S2_count_single_balanced_20261116/ckpt/mme_vla_suite/k0_count_balanced/399'
base=ROOT.parent/'acm_vla/vendor/robomme_policy_learning/runs/harvestmem_v3_S2_20261111/k0/ckpt/mme_vla_suite/k0/11999'
jobs=[('new_chunk8',new,8),('new_chunk4',new,4),('base_chunk16',base,16),('old_chunk8',old,8)]
with ThreadPoolExecutor(max_workers=4) as pool:
 futures=[pool.submit(lane,label,checkpoint,seeds,gpu,chunk) for gpu,(label,checkpoint,chunk) in enumerate(jobs)]
 rows=[r for f in futures for r in f.result()]
(RUN/'comparison_summary.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows),flush=True)

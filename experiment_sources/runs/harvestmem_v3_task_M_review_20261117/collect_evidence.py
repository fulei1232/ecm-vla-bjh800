"""Read-only evidence for the M task-document review; no model or simulation runs."""
import collections
import datetime
import hashlib
import json
import math
from pathlib import Path

root = Path('/media/fulei/fuleivla/ecm_vla')
files = {
    'task_document': ('reports/harvestmem_v3_codex_tasks_20261117_M.md', [(7, 12), (18, 21), (28, 55), (61, 70), (89, 109)]),
    'finish_detection': ('fruit_picking/task_v2_env.py', [(195, 199)]),
    'finish_outcome': ('fruit_picking/task_v2_spec.py', [(93, 107)]),
    'count_aware_tracker': ('scripts/harvestmem_v3/oracle.py', [(152, 154), (181, 190), (209, 216)]),
    'current_training_entry': ('scripts/harvestmem_v3/s2_train.py', [(15, 18), (71, 74), (98, 98), (107, 113)]),
    'pre_fix_training_entry': ('runs/harvestmem_v3_S2_count_pipeline_20261116/source_before_worker_fix/scripts/harvestmem_v3/s2_train.py', [(116, 130)]),
    'event_diagnosis': ('runs/harvestmem_v3_S2_count_event_rootcause_20261117/diagnosis_report.txt', []),
}
result = {'review_date': '2026-11-17', 'collected_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'scope': 'read-only source and existing records; no training, rollout, or new decision-point extraction', 'files': {}}
for key, (relative, ranges) in files.items():
    path = root / relative
    item = {'path': str(path), 'exists': path.exists()}
    if path.exists():
        raw = path.read_bytes()
        lines = raw.decode().splitlines()
        item.update(sha256=hashlib.sha256(raw).hexdigest(), excerpts=[{'line': i, 'text': line} for i, line in enumerate(lines, 1) if any(a <= i <= b for a, b in ranges)])
    result['files'][key] = item
episodes = json.loads((root / 'data/harvestmem_v3_dataset_20261110/meta/episodes.json').read_text())
count = [e for e in episodes if e['task'] == 'FruitCount']
nominal_events = sum(e['n_pick'] for e in count)
result['metadata_counts'] = {'total_episodes': len(episodes), 'count_episodes': len(count), 'N_histogram': dict(collections.Counter(e['n_pick'] for e in count)), 'nominal_deposits_from_N': nominal_events, 'nominal_stop_points': len(count), 'always_continue_nominal_accuracy': 1 - len(count) / nominal_events, 'note': 'Expected points from metadata only; not newly extracted or temporally validated decision labels.'}
for name in ['worker_sampler_before.json', 'worker_sampler_after_nm.json']:
    path = root / 'runs/harvestmem_v3_S2_count_pipeline_20261116' / name
    records = json.loads(path.read_text())
    result[name] = [{k: e[k] for k in ('timestep', 'parent_valid_tokens', 'worker_valid_tokens', 'mismatched_fields')} for e in records]
result['zero_attention_token_counterexample'] = {'q': 1, 'original_k': [1], 'original_v': [1], 'original_output': 1, 'appended_k': 0, 'appended_v': 0, 'new_output': math.e / (math.e + 1), 'note': 'Mathematical counterexample to identity from appending an unmasked zero token; not a run of the proposed adapter.'}
print(json.dumps(result, ensure_ascii=False, indent=2))

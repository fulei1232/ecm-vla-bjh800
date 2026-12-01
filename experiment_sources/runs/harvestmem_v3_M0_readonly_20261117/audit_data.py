"""M0: read existing Count demonstrations only; no policy, optimizer or environment."""
import collections
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
OUT = ROOT / 'runs/harvestmem_v3_M0_readonly_20261117'
SALT = 'harvestmem_M0_layout_split_v1_20261117'


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def summary(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    return {'n': len(a), 'min': float(a.min()), 'median': float(np.median(a)),
            'max': float(a.max())} if len(a) else {'n': 0}


def release_candidates(rows, basket):
    """Existing opening thresholds; causal release attempts, NOT entry confirmation."""
    armed = False
    streak = 0
    first_open = None
    both_open = None
    events = []
    center = np.asarray(basket['center'])
    for i, row in enumerate(rows):
        q = row['gripper_qpos']
        if max(q) <= .03:
            armed, streak, first_open, both_open = True, 0, None, None
        if not armed:
            continue
        if first_open is None and q[0] >= .035:
            first_open = i
        if both_open is None and min(q) >= .035:
            both_open = i
        streak = streak + 1 if min(q) >= .0392 else 0
        if streak >= 3:
            pos = np.asarray(row['tcp_pos'])
            in_release_region = bool(np.all(abs(pos[:2] - center[:2]) < basket['inner_half'])
                                     and pos[2] > center[2] + basket['height'])
            events.append({'t_open035_first': first_open, 't_open035_both': both_open,
                           't_release_complete': i, 'above_basket': in_release_region})
            armed = False
    return events


def main():
    assert OUT.is_dir()
    basket_check = {'center': [0,0,0], 'inner_half': .1, 'height': .1}
    fake = [{'gripper_qpos': [q,q], 'tcp_pos': [0,0,.5], 'n_in_basket': 0} for q in [.02,.02,.036,.04,.04,.04,.04,.04]]
    got = release_candidates(fake, basket_check)
    assert len(got)==1 and got[0]['t_release_complete']==5
    altered = [{**g,'n_in_basket':999,'phase':'return','target':999} for g in fake]
    assert got == release_candidates(altered, basket_check)
    metadata = json.loads((ROOT / 'data/harvestmem_v3_dataset_20261110/meta/episodes.json').read_text())
    episodes = [e for e in metadata if e['task'] == 'FruitCount']
    assert len(episodes) == 200 and {e['global_episode'] for e in episodes} == set(range(200))
    manifests, groups, inputs = {}, collections.defaultdict(list), []
    for ep in episodes:
        base = Path(ep['h5']).parent.parent
        path = base / f"ep{ep['train_episode']}_manifest.json"
        raw = path.read_bytes()
        m = json.loads(raw)
        assert m['success'] and m['task'] == 'count' and m['N'] == ep['n_pick']
        assert m['h5_sha256'] == ep['h5_sha256'] and m['gt_sha256'] == ep['gt_sha256']
        manifests[ep['global_episode']] = (m, base)
        groups[m['r12_layout_sha256']].append(ep)
        inputs.append({'path': str(path), 'sha256': digest(raw)})
    assert len(groups) == 100 and all(len(g) == 2 for g in groups.values())
    strata = collections.defaultdict(list)
    for key, group in groups.items():
        ns = {e['n_pick'] for e in group}
        assert len(ns) == 1
        assert {manifests[e['global_episode']][0]['purpose'] for e in group} == {'train_clean', 'train_dart'}
        strata[next(iter(ns))].append(key)
    allocation = {n: len(g) // 5 for n, g in strata.items()}
    extra = 20 - sum(allocation.values())
    for n in sorted(strata, key=lambda n: (-(len(strata[n]) % 5), n))[:extra]:
        allocation[n] += 1
    holdout = set()
    for n, keys in strata.items():
        ordered = sorted(keys, key=lambda key: digest((SALT + ':' + key).encode()))
        holdout.update(ordered[:allocation[n]])
    assert len(holdout) == 20
    split_rows = []
    for key, group in sorted(groups.items()):
        for ep in group:
            m, _ = manifests[ep['global_episode']]
            split_rows.append({'global_episode': ep['global_episode'], 'source_episode': ep['train_episode'],
                               'purpose': m['purpose'], 'metadata_seed': ep['seed'],
                               'actual_layout_seed': m['r12_layout_seed'], 'layout_sha256': key,
                               'N': ep['n_pick'], 'split': 'holdout' if key in holdout else 'train',
                               'base_model_previously_saw_this_layout': True})
    split_rows.sort(key=lambda x: x['global_episode'])
    split_map = {e['global_episode']: e['split'] for e in split_rows}
    save('layout_split.json', {'protocol': 'N-stratified largest-remainder 20/100 layout holdout; SHA256 salted ordering; no actions/outcomes used',
                             'salt': SALT, 'holdout_layouts_by_N': allocation, 'rows': split_rows,
                             'reserved_not_opened': ['dev expert episode 232', 'policy seed 1197 failure/overpick records'],
                             'scope': 'adapter/probe holdout; all layouts were in S2 base training'})
    events, episode_checks, candidates = [], [], []
    for ep in episodes:
        eid = ep['global_episode']
        m, base = manifests[eid]
        raw = (base / m['gt']).read_bytes()
        assert digest(raw) == m['gt_sha256']
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        assert len(rows) == ep['timesteps'] and all(row['timestep'] == i for i, row in enumerate(rows))
        inputs.append({'path': str(base / m['gt']), 'sha256': digest(raw)})
        hp = Path(ep['h5'])
        stat = hp.stat()
        with h5py.File(hp, 'r') as h5:
            group = h5[f"episode_{ep['h5_episode']}"]
            layout = json.loads(group['setup/layout_json'][()])
            basket = layout['basket']
            assert layout['n_pick'] == m['N']
            counts = []
            for row in rows:
                pos = np.asarray([f['pos'] for f in row['fruits']])
                rel = pos - np.asarray(basket['center'])
                inside = ((abs(rel[:, 0]) < basket['inner_half']) & (abs(rel[:, 1]) < basket['inner_half'])
                          & (rel[:, 2] > 0) & (rel[:, 2] < basket['height']))
                inside &= np.asarray([f['present'] for f in row['fruits']], bool)
                # Cross-check original geometric label for every actor, before excluding windfalls.
                assert np.array_equal(inside, [f['in_basket'] for f in row['fruits']])
                k = sum(bool(yes) and not f['wind_detached'] for yes, f in zip(inside, row['fruits']))
                assert k == row['n_in_basket']
                counts.append(k)
            counts = np.asarray(counts)
            entry = (np.flatnonzero(np.diff(counts) > 0) + 1).tolist()
            assert np.all(np.diff(counts) >= 0) and counts[-1] == m['N']
            assert entry == [x['step'] for x in m['basket_entries']]
            cand_all = release_candidates(rows, basket)
            cand = [x for x in cand_all if x['above_basket']]
            candidates.extend({'global_episode': eid, 'split': split_map[eid], **x} for x in cand_all)
            boundary = [i for i in range(1, len(rows))
                        if rows[i-1]['grounded_subgoal'] == 'place the fruit in the basket'
                        and rows[i]['grounded_subgoal'] != rows[i-1]['grounded_subgoal']]
            own = [x['step'] for x in m['own_release_events']]
            aligned = len(cand) == len(entry) == len(boundary) == len(own) == m['N']
            episode_checks.append({'global_episode': eid, 'frames': len(rows), 'N': m['N'], 'physical_events': len(entry),
                                   'release_candidates_in_basket_region': len(cand), 'release_candidates_elsewhere': len(cand_all)-len(cand),
                                   'expert_boundaries': len(boundary), 'one_to_one_order_alignment': aligned,
                                   'geometry_and_same_frame_count_mismatches': 0})
            # Preserve every mismatch; never silently discard a problematic episode.
            if not aligned:
                save(f'episode_{eid}_alignment_failure.json', {'entry': entry, 'candidates': cand, 'boundary': boundary, 'own': own})
            assert len(entry) == len(boundary) == len(own) == m['N']
            previous_boundary = 30
            for j, (t_entry, t_boundary, t_own) in enumerate(zip(entry, boundary, own)):
                # Offline label join only. The causal detector above never reads boundaries or counts.
                matched = [c for c in cand if previous_boundary < c['t_release_complete'] <= t_boundary]
                candidate = matched[0] if len(matched) == 1 else {
                    't_open035_first': None, 't_open035_both': None,
                    't_release_complete': None, 'above_basket': None}
                t = candidate['t_release_complete']
                expert = rows[t_boundary]['grounded_subgoal']
                label = 'stop' if expert == 'return to rest and hold still' else 'continue' if expert.startswith('pick ') else 'unknown'
                assert label != 'unknown'
                e = {'global_episode': eid, 'source_episode': ep['train_episode'], 'split': split_map[eid],
                     'layout_seed': m['r12_layout_seed'], 'layout_sha256': m['r12_layout_sha256'],
                     'purpose': m['purpose'], 'N': m['N'], 'event_index': j+1, 't_entry': t_entry,
                     **candidate, 't_expert_boundary': t_boundary, 't_manifest_own_release': t_own,
                     'candidate_match_count': len(matched),
                     'causal_release_attempt_count_at_boundary': sum(c['t_release_complete'] <= t_boundary for c in cand),
                     'k_at_open035_first': int(counts[candidate['t_open035_first']]) if t is not None else None,
                     'k_at_release_complete': int(counts[t]) if t is not None else None, 'k_at_expert_boundary': int(counts[t_boundary]),
                     'expert_decision': label, 'entry_minus_open035_first': t_entry-candidate['t_open035_first'] if t is not None else None,
                     'entry_minus_open035_both': t_entry-candidate['t_open035_both'] if t is not None else None,
                     'release_complete_minus_entry': t-t_entry if t is not None else None, 'boundary_minus_entry': t_boundary-t_entry,
                     'terminal_minus_candidate': len(rows)-1-t if t is not None else None,
                     'candidate_is_validated_entry_detector': False}
                if t is None:
                    interval = rows[previous_boundary+1:t_boundary+1]
                    e['missing_candidate_diagnosis'] = json.dumps({
                        'interval_start': previous_boundary+1, 'interval_end': t_boundary,
                        'minimum_of_max_finger_qpos': min(max(g['gripper_qpos']) for g in interval),
                        'minimum_first_finger_qpos': min(g['gripper_qpos'][0] for g in interval),
                        'minimum_second_finger_qpos': min(g['gripper_qpos'][1] for g in interval),
                        'entry_region_trace': [{key:g[key] for key in ['timestep','tcp_pos','gripper_qpos','gripper_action','n_in_basket']} for g in rows[max(previous_boundary+1,t_entry-8):t_boundary+1]]})
                else:
                    e['missing_candidate_diagnosis'] = ''
                # Same-frame H5 observations, not expert phases, validate sensor indexing.
                for at in sorted(x for x in {candidate['t_open035_first'], t, t_entry, t_boundary} if x is not None):
                    observed = np.asarray(group[f'timestep_{at}/obs/gripper_state'][()])
                    assert np.max(abs(observed-np.asarray(rows[at]['gripper_qpos']))) < 1e-7
                if t is None:
                    events.append(e)
                    previous_boundary = t_boundary
                    continue
                p0 = np.asarray(rows[t]['tcp_pos'])
                rest = np.asarray(rows[0]['tcp_pos'])
                e['tcp_distance_to_rest_at_candidate_m'] = float(np.linalg.norm(p0-rest))
                for w in (4, 8, 16, 24, 32):
                    if t+w < len(rows):
                        p1 = np.asarray(rows[t+w]['tcp_pos'])
                        e[f'tcp_motion_{w}_m'] = float(np.linalg.norm(p1-p0))
                        e[f'rest_distance_change_{w}_m'] = float(np.linalg.norm(p1-rest)-np.linalg.norm(p0-rest))
                events.append(e)
                previous_boundary = t_boundary
        after = hp.stat()
        assert (stat.st_size, stat.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        inputs.append({'path': str(hp), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                       'verification': 'read-only HDF5 access and before/after stat; no full HDF5 content rehash'})
        if eid % 20 == 0:
            print('processed', eid, 'events', len(events), flush=True)
    save('input_manifest.json', inputs)
    save('episode_checks.json', episode_checks)
    save('release_candidates.json', candidates)
    with (OUT/'decision_points.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for e in events for k in e)))
        writer.writeheader()
        writer.writerows(events)
    stats = {'episodes': len(episodes), 'frames': sum(x['frames'] for x in episode_checks), 'layout_groups': len(groups),
             'split_episodes': dict(collections.Counter(x['split'] for x in split_rows)),
             'alignment_failures': [x for x in episode_checks if not x['one_to_one_order_alignment']],
             'decision_points': len(events), 'labels': dict(collections.Counter(x['expert_decision'] for x in events)),
             'points_by_split_and_label': dict(collections.Counter(x['split']+'_'+x['expert_decision'] for x in events)),
             'candidate_missing_events': [{'global_episode': x['global_episode'], 'event_index': x['event_index'], 'split': x['split']} for x in events if x['t_release_complete'] is None],
             'first_open_has_previous_count': sum(x['k_at_open035_first'] is not None and x['k_at_open035_first'] != x['event_index'] for x in events),
             'release_complete_count_mismatch': sum(x['k_at_release_complete'] is not None and x['k_at_release_complete'] != x['event_index'] for x in events),
             'boundary_count_mismatch': sum(x['k_at_expert_boundary'] != x['event_index'] for x in events),
             'always_continue_accuracy': sum(x['expert_decision']=='continue' for x in events)/len(events),
             'causal_attempt_counter_accuracy_at_expert_boundaries': sum((x['causal_release_attempt_count_at_boundary']>=x['N'])==(x['expert_decision']=='stop') for x in events)/len(events),
             'causal_attempt_counter_stop_recall': sum(x['causal_release_attempt_count_at_boundary']>=x['N'] for x in events if x['expert_decision']=='stop')/sum(x['expert_decision']=='stop' for x in events),
             'attempt_counter_baseline_caveat': 'Causal sensor-only release candidate ordinal, scored at privileged expert boundaries on successful demonstrations only; not a validated entry detector or closed-loop result.',
             'no_model_or_classifier_fitted': True,
             'timing': {key: summary([x[key] for x in events]) for key in ['entry_minus_open035_first','entry_minus_open035_both','release_complete_minus_entry','boundary_minus_entry','terminal_minus_candidate']},
             'expert_motion': {label: {key: summary([e.get(key) for e in events if e['expert_decision']==label]) for key in ['tcp_distance_to_rest_at_candidate_m','tcp_motion_4_m','tcp_motion_8_m','tcp_motion_16_m','tcp_motion_32_m','rest_distance_change_16_m']} for label in ['continue','stop']}}
    save('data_summary.json', stats)
    assert len(events) == sum(e['n_pick'] for e in episodes)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

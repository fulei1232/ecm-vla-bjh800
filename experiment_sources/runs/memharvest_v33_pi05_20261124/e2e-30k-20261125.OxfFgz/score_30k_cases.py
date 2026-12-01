"""Check end-to-end rollouts against scene truth and report the earliest visible error."""

import argparse
from collections import Counter
import json
from math import dist
from pathlib import Path

from harness.specification import solve_groups


def best(rows, key, choose):
    if not rows:
        return []
    value = choose(map(key, rows))
    return [x for x in rows if key(x) == value]


def oracle(index, fruits, dynamic):
    if index == 1:
        return 1, {dynamic['6']} if '6' in dynamic else set()
    if index == 12:
        return 0, set()
    count = 2 if index in (6, 8) else 1
    rows = list(fruits.values())
    if index in (2, 5, 6, 10):
        rows = [fruit for fruit in rows if not fruit['scarred']]
    if index in (5, 14):
        rows = [fruit for fruit in rows if fruit['ripeness_score'] == 2]
    if index in (11, 13):
        rows = [fruit for fruit in rows if fruit['ripeness_score'] == 0]
    if index in (2, 4, 7, 10, 11):
        rows = best(rows, lambda x: x['diameter_mm'], max if index in (2, 10) else min)
    if index == 3:
        rows = best(rows, lambda x: x['ripeness_score'], max)
    if index == 9:
        rows = best(rows, lambda x: x['center_m'][2], min)
    return count, {x['id'] for x in rows}


def matching_ids(nodes, physical):
    found = {}
    for identity, node in nodes.items():
        if node.get('anchor_std_m') is None:
            continue
        candidate = min(physical.values(), key=lambda row: dist(node['anchor_std_m'], row['center_m']))
        if dist(node['anchor_std_m'], candidate['center_m']) < .06:
            found[identity] = candidate['id']
    if len(set(found.values())) != len(found):
        # An alias or duplicate detection cannot resolve a numeric command unambiguously.
        counts = Counter(found.values())
        found = {identity: fruit for identity, fruit in found.items() if counts[fruit] == 1}
    return found


def score(path, scenes):
    result = json.loads(path.read_text())
    index = int(result['slug'][2:4])
    events = list(map(json.loads, path.with_name('events.jsonl').read_text().splitlines()))
    init = next(e['nodes'] for e in events if e['type'] == 'MEMORY_INITIALIZED')
    fruits = {slot['id']: slot | {'scarred': slot['id'] in result['scarred_physical_slots']}
              for slot in scenes[result['scene']]['slots'] if slot['present']}
    dynamic = matching_ids(init, fruits)
    defect_results = next((e['results'] for e in events if e['type'] == 'DEFECT_INSPECTION'), {})
    misclassified_defects = sorted(
        dynamic[identity] for identity, prediction in defect_results.items()
        if identity in dynamic and prediction.get('scarred') is not None
        and prediction['scarred'] != fruits[dynamic[identity]]['scarred']
    )
    count, allowed = oracle(index, fruits, dynamic)
    feasible = len(allowed) >= count
    accepted = next((e['spec'] for e in events if e['type'] == 'SPEC_ACCEPTED'), None)
    inverse = {physical: identity for identity, physical in dynamic.items()}
    by_truth = [
        dict(id=inverse.get(identity, identity), ripeness_score=s['ripeness_score'],
             diameter_mm=s['diameter_mm'], height_m=s['center_m'][2], scarred=s['scarred'])
        for identity, s in fruits.items()
    ]

    def physical_ids(ids):
        return [dynamic.get(identity, identity) for identity in ids]

    if accepted is None:
        compile_ok, truth_plan = not feasible and index == 1, []
    else:
        try:
            planned, _ = solve_groups(accepted, by_truth)
        except ValueError:
            compile_ok, truth_plan = False, []
        else:
            truth_plan = physical_ids([identity for group in planned for identity in group])
            quota = [group['count'] for group in accepted['groups']]
            compile_ok = all(isinstance(n, int) for n in quota) and sum(quota) == count
            compile_ok &= len(truth_plan) == (count if feasible else 0) and set(truth_plan) <= allowed
    emitted = [e['target'] for e in events if e['type'] == 'PICK_DISPATCHED']
    dispatched = physical_ids(emitted)
    routable = len(set(dynamic.values()) & allowed) >= count
    dispatch_ok = (feasible and set(dispatched) <= allowed or not dispatched)
    first_dispatch_ok = (feasible and dispatched[0] in allowed) if dispatched else not (feasible and count > 0)
    truth = result['judge']['physical_truth']
    basket = truth['basket']
    fallen = sorted(set(truth['detached']) - set(basket))
    report = result['report']
    ok_basket = len(basket) == (count if feasible else 0) and set(basket) <= allowed
    motion_ok = not fallen and truth['rest_error_rad'] < .05
    reports_truth = Counter(report['delivered']) == Counter(result['judge']['basket'])
    strict = (ok_basket and motion_ok and reports_truth and report['success'] == feasible
              and (not dispatched if count == 0 or not feasible else True))
    first_issue = None
    if not strict:
        if feasible and not routable:
            first_issue = 'perception'
        elif not compile_ok:
            first_issue = 'compilation'
        elif not first_dispatch_ok:
            first_issue = 'attribute_perception' if dispatched and dispatched[0] in misclassified_defects else 'dispatch'
        elif not (ok_basket and motion_ok):
            first_issue = 'execution'
        else:
            first_issue = 'settlement'
    return dict(
        case=index, slug=result['slug'], scene=result['scene'], instruction=result['instruction'],
        allowed=sorted(allowed), count=count, physically_feasible=feasible, detected=dynamic,
        missing_eligible=sorted(allowed - set(dynamic.values())), misclassified_defects=misclassified_defects,
        model_reported_success=report['success'], physical_basket=basket, fallen=fallen,
        rest_error_rad=truth['rest_error_rad'], report_delivered=report['delivered'],
        dispatched=dispatched, dispatched_visual_ids=emitted, spec=accepted, truth_plan=truth_plan,
        compile_ok=compile_ok, dispatch_ok=dispatch_ok, first_dispatch_ok=first_dispatch_ok,
        basket_ok=ok_basket, reports_truth=reports_truth,
        strict_pass=strict,
        false_success=report['success'] and not (feasible and ok_basket and motion_ok and reports_truth),
        first_issue=first_issue, event_counts=dict(Counter(e['type'] for e in events)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    scenes = {row['id']: row for row in json.loads(args.scenes.read_text())['scenes']}
    paths = list(args.out.glob('group-*/ep*/result.json'))
    current = sorted((score(p, scenes) for p in paths), key=lambda r: r['case'])
    reference = sorted((score(p, scenes) for p in args.reference.glob('ep*/result.json')), key=lambda r: r['case'])
    assert len(reference) == 10
    if not args.partial:
        assert [r['case'] for r in current] == list(range(1, 15))
    paired = [r for r in current if r['case'] <= 10]
    for row in paired:
        prior = reference[row['case'] - 1]
        assert (row['scene'], row['instruction']) == (prior['scene'], prior['instruction'])
    for label, rows in [('20k', reference), ('30k same cases', paired), ('30k all', current)]:
        print(label, dict(total=len(rows), physical=sum(r['basket_ok'] for r in rows),
                          harness_claimed=sum(r['model_reported_success'] for r in rows),
                          strict_passed=sum(r['strict_pass'] for r in rows),
                          false_success=sum(r['false_success'] for r in rows),
                          issues=dict(Counter(r['first_issue'] for r in rows if r['first_issue']))))
    for r in current:
        print(r['case'], r['instruction'], r['allowed'], r['dispatched'], r['physical_basket'],
              r['model_reported_success'], r['strict_pass'], r['first_issue'], r['false_success'])
    if not args.partial:
        (args.out / 'audit.json').write_text(
            json.dumps(dict(current=current, reference_20k=reference), ensure_ascii=False, indent=2) + '\n'
        )


if __name__ == '__main__':
    main()

"""Run real Qwen compilation and the Harness against a labeled ideal orchard."""

import argparse
import json
from pathlib import Path

from harness.compiler import Compiler, QwenBackend
from harness.memory import Journal, Memory
from harness.runtime import Harness
from ideal_orchard import IdealOrchard, observed_slots


def judge(kind, slots, report, truth, fault=None):
    ids = truth['basket']
    by_id = {s['id']:s for s in slots}
    check = report['delivered'] == ids and len(ids)==len(set(ids))
    if fault in ('uncertain',):
        return set(report['delivered']) <= set(ids) and not report['success'] and bool(report['unverified'])
    if fault == 'wrong':
        return check and not report['success'] and bool(report['wrong_fruit'])
    if fault == 'always_miss':
        return check and not report['success'] and not ids and report['retries'] <= 3
    if fault == 'update':
        return check and report['success'] and len(ids)==2 and len(report['previous_instructions'])==1
    if kind == 'two':
        return check and report['success'] and len(ids)==2
    if kind == 'ripe':
        expected = {s['id'] for s in slots if s['ripeness_score']==2}
        return check and report['success'] and set(ids)==expected
    if kind == 'largest':
        top = sorted(slots, key=lambda s:(-s['diameter_mm'],s['id']))[:2]
        return check and report['success'] and [by_id[i]['diameter_mm'] for i in ids]==[s['diameter_mm'] for s in top]
    if kind == 'mixed':
        size = sorted(s['diameter_mm'] for s in slots)
        return check and report['success'] and [by_id[i]['diameter_mm'] for i in ids]==[size[-1],size[0]]
    if kind == 'shortage':
        return check and not report['success'] and len(ids)==len(slots) and report['constraints'][0]['deficit']==6-len(slots)
    if kind == 'defects':
        ripe = sorted(s['id'] for s in slots if s['ripeness_score']==2 and not s['scarred'])[:2]
        remainder = [s for s in slots if not s['scarred'] and s['id'] not in ripe]
        largest = sorted(remainder, key=lambda s:(-s['diameter_mm'],s['id']))[:1]
        expected = ripe + [s['id'] for s in largest]
        return check and ids == expected and report['success'] == (len(ripe)==2 and bool(largest))
    raise ValueError(kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit-scenes', type=int, default=15)
    parser.add_argument('--scene', help='Scene ID for a single interactive instruction')
    parser.add_argument('--instruction', help='Run one instruction instead of the development suite')
    parser.add_argument('--fault', choices=('miss','timeout','drop','windfall','wrong','veto','duplicate',
                                           'uncertain','arbitrate','always_miss','update'))
    parser.add_argument('--faults-only', action='store_true')
    parser.add_argument('--defects-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    compiler = Compiler(QwenBackend(args.model))
    scenes = json.loads(args.scenes.read_text())['scenes'][:args.limit_scenes]
    if args.instruction:
        scene = next((scene for scene in scenes if args.scene is None or scene['id']==args.scene), None)
        if scene is None:
            parser.error('Unknown scene')
        journal = Journal(args.out/'events.jsonl')
        world = IdealOrchard(observed_slots(scene), args.fault)
        harness = Harness(compiler, world, journal)
        try:
            report = harness.run(args.instruction)
        finally:
            journal.close()
        assert Memory.replay(journal.path) == harness.memory.nodes
        result = dict(executor='ideal synthetic perception and receipts', scene=scene['id'],
                      instruction=args.instruction, report=report, judge=world.truth(), vlm_calls=compiler.calls)
        (args.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(report,ensure_ascii=False),flush=True)
        return 0
    cases = []
    for scene in [] if args.faults_only else scenes:
        for kind, text in [('two','摘两个。'),('ripe','只摘熟的，都摘完。'),
                           ('largest','挑两个最大的。'),('mixed','一个最大的和一个最小的。'),
                           ('defects','先摘两个熟的，再摘一个最大的，有疤的别摘。')]:
            cases.append((scene,kind,text,None))
    for fault in ('miss','timeout','drop','windfall','wrong','veto','duplicate','uncertain','arbitrate','always_miss','update'):
        cases.append((scenes[0],'two','摘两个。',fault))
    short = next(s for s in scenes if sum(f['present'] for f in s['slots']) < 6)
    cases.append((short,'shortage','摘六个。',None))
    if args.defects_only:
        cases = [case for case in cases if case[1]=='defects']
    outcomes = []
    for index,(scene,kind,text,fault) in enumerate(cases):
        slots=observed_slots(scene)
        if kind == 'defects':
            largest = max(slots,key=lambda slot:(slot['diameter_mm'],slot['id']))['id']
            for slot in slots:
                slot['scarred'] = slot['id']==largest
        world=IdealOrchard(slots,fault)
        case_dir=args.out/f'{index:03d}-{scene["id"]}-{fault or kind}'
        case_dir.mkdir()
        journal=Journal(case_dir/'events.jsonl')
        calls_before=len(compiler.calls)
        try:
            report=Harness(compiler,world,journal).run(text)
        finally:
            journal.close()
        assert Memory.replay(case_dir/'events.jsonl') is not None
        truth=world.truth()
        passed=judge(kind,slots,report,truth,fault)
        item=dict(case=index,scene=scene['id'],kind=kind,fault=fault,passed=passed,
                  report=report,judge=truth,vlm_calls=compiler.calls[calls_before:])
        (case_dir/'result.json').write_text(json.dumps(item,ensure_ascii=False,indent=2)+'\n')
        outcomes.append(dict(case=index,scene=scene['id'],kind=kind,fault=fault,passed=passed,
                             claimed_success=report['success'],delivered=len(truth['basket'])))
        print(json.dumps(outcomes[-1],ensure_ascii=False),flush=True)
    summary=dict(executor='ideal synthetic perception and receipts', model=str(args.model),
                 total=len(outcomes),passed=sum(r['passed'] for r in outcomes),
                 model_calls=len(compiler.calls),cases=outcomes)
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},ensure_ascii=False),flush=True)
    return 0 if summary['passed']==summary['total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

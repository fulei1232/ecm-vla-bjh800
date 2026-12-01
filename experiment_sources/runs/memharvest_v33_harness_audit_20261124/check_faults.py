"""Inject one deterministic execution fault per scene and check the ledger against the basket."""

import argparse
import json
from pathlib import Path

from harness.compiler import Compiler
from harness.memory import Journal, Memory
from harness.runtime import Harness
from ideal_orchard import IdealOrchard, observed_slots


def spec(count, rank=None):
    return dict(groups=[dict(count=count,mode='exact',where=[],rank=rank or [],
                             ids=[],relax_where=[])],exclude_ids=[])


class CompiledFaultCase:
    def generate(self, messages, schema):
        text=messages[-1]['content']
        if 'vacant' in schema['properties']:
            return json.dumps(dict(vacant=True if '该果位已空' in text else None))
        if '接下来再摘一个最大的' in text:
            return json.dumps(spec(1,rank=[dict(field='diameter_mm',direction='desc')]))
        return json.dumps(spec(2))


def evaluate(fault, world, report, slots):
    basket=world.basket
    if len(basket)!=len(set(basket)) or report['retries']>3 or not set(report['delivered'])<=set(basket):
        return False
    if fault in ('wrong','uncertain'):
        return (not report['success'] and world.actual_pick_calls==1 and len(basket)==1 and
                bool(report['wrong_fruit'] if fault=='wrong' else report['unverified']))
    if fault=='always_miss':
        return not report['success'] and not basket and not report['delivered']
    if fault=='update':
        by_id={slot['id']:slot['diameter_mm'] for slot in slots}
        return (report['success'] and len(basket)==2 and report['version']==2 and
                len(report['previous_instructions'])==1 and
                by_id[basket[1]]==max(size for id,size in by_id.items() if id!=basket[0]))
    expected_attempts = 3 if fault in ('miss','timeout','drop','veto') else 2
    return (report['success'] and basket==report['delivered'] and len(basket)==2 and
            world.actual_pick_calls==expected_attempts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True)
    faults=('miss','timeout','drop','windfall','wrong','veto','duplicate','uncertain','arbitrate','always_miss','update')
    rows=[]
    for scene in json.loads(args.scenes.read_text())['scenes']:
        slots=observed_slots(scene)
        for fault in faults:
            world=IdealOrchard(slots,fault)
            journal=Journal(args.out/f'{scene["id"]}-{fault}'/'events.jsonl')
            harness=Harness(Compiler(CompiledFaultCase()),world,journal)
            try:
                report=harness.run('摘两个。')
            finally:
                journal.close()
            passed=evaluate(fault,world,report,slots) and Memory.replay(journal.path)==harness.memory.nodes
            rows.append(dict(scene=scene['id'],fault=fault,passed=passed,report=report,basket=world.basket))
    summary=dict(passed=sum(r['passed'] for r in rows),total=len(rows))
    (args.out/'results.json').write_text(json.dumps(dict(summary=summary,cases=rows),ensure_ascii=False,indent=2)+'\n')
    print(summary,flush=True)
    for row in rows:
        if not row['passed']:
            print(row,flush=True)


if __name__=='__main__':
    main()

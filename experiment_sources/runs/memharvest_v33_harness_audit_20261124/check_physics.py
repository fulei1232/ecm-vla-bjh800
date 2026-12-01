"""Re-run selected audited instructions in MuJoCo using their compiled specifications."""

import argparse
import json
from pathlib import Path

from check_instructions import cases
from harness.memory import Journal
from harness.runtime import Harness
from physics import Orchard


class SilentOrchard(Orchard):
    def draw(self, data):
        pass


class AcceptedCompiler:
    def __init__(self, specification):
        self.specification = specification

    def compile(self, instruction, observed):
        return self.specification

    def arbitrate(self, target, evidence):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--result-dir',type=Path,required=True)
    parser.add_argument('--case',required=True)
    args=parser.parse_args()
    collection=args.repo/'runs/memharvest_v33_collection_v2_20261124'
    settings=json.loads((collection/'scenes.json').read_text())['scenes']
    setting_keys={(c.scene,c.kind):c for c in cases(settings)}
    spec_scene,spec_kind=args.case.rsplit('/',1)
    case=setting_keys[(spec_scene,spec_kind)]
    setting=next(s for s in settings if s['id']==case.scene)
    source=args.audit/(case.scene+'-'+case.kind)/'events.jsonl'
    events=[json.loads(line) for line in source.read_text().splitlines()]
    spec=next(e['spec'] for e in events if e['type']=='SPEC_ACCEPTED')
    directory=args.result_dir/(case.scene+'-'+case.kind)
    journal=Journal(directory/'events.jsonl')
    world=SilentOrchard(args.repo,collection,setting,None,lambda:None)
    try:
        report=Harness(AcceptedCompiler(spec),world,journal).run(case.instruction)
        basket=world.basket()
        trials=world.trials
    finally:
        world.close()
        journal.close()
    by_id={s['id']:s for s in case.slots}
    actual=[by_id[id][case.field] for id in report['delivered']]
    order=list if case.ordered else sorted
    matches=order(actual)==order(case.expected)
    if case.kind=='reserve_named':
        matches=len(actual)==2 and actual[-1]==case.expected[-1] and len(set(actual))==2
    if case.kind=='threshold':
        matches=len(actual)==len(case.expected) and all(by_id[id]['diameter_mm']>=58 for id in actual)
    physical_agreement=set(report['delivered'])==set(basket)
    passed=matches and physical_agreement and report['success']==case.success
    result=dict(scene=case.scene,kind=case.kind,instruction=case.instruction,passed=passed,
                physical_agreement=physical_agreement,expected=case.expected,actual=actual,basket=basket,
                report=report,motion=trials,compiled_from=str(source))
    (directory/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(scene=case.scene,kind=case.kind,passed=passed,basket=basket,
                          attempts=report['attempts'],expected=case.expected,actual=actual,
                          claimed_success=report['success']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()

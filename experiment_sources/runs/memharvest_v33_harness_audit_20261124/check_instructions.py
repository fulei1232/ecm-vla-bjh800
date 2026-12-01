"""Exercise real language compilation and compare closed-loop outcomes to independent expectations."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from harness.compiler import Compiler, QwenBackend, compile_messages
from harness.memory import Journal, Memory
from harness.runtime import Harness
from harness.specification import SPEC_SCHEMA
from ideal_orchard import IdealOrchard, observed_slots


@dataclass
class Case:
    scene: str
    kind: str
    instruction: str
    slots: list
    expected: list
    field: str = 'id'
    success: bool = True
    ordered: bool = True
    required: int | None = None


def cases(settings):
    for scene in settings:
        name, slots = scene['id'], observed_slots(scene)
        ids = [slot['id'] for slot in slots]
        levels = [s['ripeness_score'] for s in slots]
        sizes = sorted(s['diameter_mm'] for s in slots)
        heights = sorted(s['height_m'] for s in slots)
        green = [0] if 0 in levels else []
        yield Case(name,'green','摘一个青的',slots,green,'ripeness_score',bool(green),required=1)
        yield Case(name,'ripe_all','熟透的都摘完，青的和半熟的留着。',slots,[2]*levels.count(2),'ripeness_score')
        yield Case(name,'smallest','只给我一颗最小的。',slots,sizes[:1],'diameter_mm',required=1)
        yield Case(name,'height_order','从低到高全部摘掉。',slots,heights,'height_m')
        fallback = sorted((n for n in levels if n in (1,2)),reverse=True)[:3]
        yield Case(name,'fallback','摘三颗熟果，不够就用半熟的补。',slots,fallback,
                   'ripeness_score',len(fallback)==3,required=3)
        yield Case(name,'reserve_named',f'先随便摘一个，再摘 {ids[0]}。',slots,[ids[1],ids[0]])
        excluded = max(slots,key=lambda s:s['height_m'])['id']
        yield Case(name,'exclude_top','最上面的别动，剩下全摘了。',slots,[id for id in ids if id!=excluded],
                   ordered=False)
        if name.endswith('-A'):
            threshold = [s['id'] for s in slots if s['diameter_mm']>=58][:2]
            yield Case(name,'threshold','只摘直径至少58毫米的，最多两颗。',slots,threshold,
                       ordered=False,required=2)
            yield Case(name,'no_pick','先别动，一个都别摘。',slots,[],required=0)
            yield Case(name,'unknown','只摘 Apple_999。',slots,[],success=False)
            yield Case(name,'numeric_alias',f'先摘{int(ids[-1][-3:])}号，再摘{int(ids[0][-3:])}号。',slots,
                       [ids[-1],ids[0]])
            yield Case(name,'leave_unripe','给我最青的一个，熟的半熟的都别摘。',slots,green,
                       'ripeness_score',bool(green),required=1)


class FirstReply:
    def __init__(self, real, text):
        self.real = real
        self.text = text

    def generate(self, messages, schema):
        if self.text is not None:
            text, self.text = self.text, None
            return text
        return self.real.generate(messages,schema)


def check(case, backend, result, out):
    compiler = Compiler(FirstReply(backend,result))
    world = IdealOrchard(case.slots)
    directory = out / (case.scene+'-'+case.kind)
    journal = Journal(directory/'events.jsonl')
    harness = Harness(compiler,world,journal)
    try:
        report = harness.run(case.instruction)
    finally:
        journal.close()
    assert Memory.replay(journal.path) == harness.memory.nodes
    board = {s['id']:s for s in case.slots}
    actual = [board[id][case.field] for id in world.basket]
    order = list if case.ordered else sorted
    # A request without preferences admits any successful first choice before the named fruit.
    matches = order(actual) == order(case.expected)
    if case.kind=='reserve_named':
        matches = len(actual)==2 and actual[-1]==case.expected[-1] and len(set(actual))==2
    if case.kind=='threshold':
        matches = len(actual)==len(case.expected) and all(board[id]['diameter_mm']>=58 for id in actual)
    requested = None if not report['constraints'] else sum(n['required'] for n in report['constraints'])
    count_ok = case.required is None or requested == case.required
    passed = (matches and count_ok and report['success']==case.success and
              world.basket==report['delivered'] and len(set(world.basket))==len(world.basket))
    return dict(scene=case.scene,kind=case.kind,instruction=case.instruction,passed=passed,
                expected=case.expected,actual=actual,expected_success=case.success,expected_count=case.required,
                report=report,basket=world.basket,vlm_calls=compiler.calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--scenes',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--only',nargs='+')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    plan = [c for c in cases(json.loads(args.scenes.read_text())['scenes'])
            if not args.only or c.kind in args.only]
    backend = QwenBackend(args.model)
    sampling = backend.params(temperature=0,max_tokens=768,
                              structured_outputs=backend.structured(json=SPEC_SCHEMA))
    rows = []
    with (args.out/'cases.jsonl').open('x') as file:
        for offset in range(0,len(plan),16):
            batch = plan[offset:offset+16]
            results = backend.engine.chat([compile_messages(c.instruction,c.slots) for c in batch],
                                          sampling_params=sampling,use_tqdm=False)
            for case,result in zip(batch,results,strict=True):
                row = check(case,backend,result.outputs[0].text,args.out)
                rows.append(row)
                file.write(json.dumps(row,ensure_ascii=False)+'\n')
                file.flush()
                print(case.scene,case.kind,row['passed'],len(row['vlm_calls']),flush=True)
    total = Counter(r['kind'] for r in rows)
    passed = Counter(r['kind'] for r in rows if r['passed'])
    summary = dict(total=len(rows),passed=sum(passed.values()),
                   coverage={kind:dict(total=count,passed=passed[kind]) for kind,count in total.items()})
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    main()

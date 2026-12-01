"""Compile nine development instructions in five synthetic orchard scenes using Qwen/vLLM."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from harness.specification import SPEC_SCHEMA, solve


SYSTEM = '''你是采摘指令编译器。输出一份 JSON 规约。使用 groups 和 exclude_ids。
每个 group 都有 count（整数或 "all"）、mode（exact 或 at_most）、where、rank、ids、relax_where。
where 和 relax_where 是过滤条件列表，每条是 {"field":属性,"op":"eq/ge/gt/le/lt","value":数字或布尔}。
rank 是空列表或 [{"field":属性,"direction":"asc/desc"}]。ids 可以有序列出指定果位，平时留空。
直径是 diameter_mm，高度是 height_m，成熟度 ripeness_score 为 0青、1半熟、2熟，疤痕 scarred 为布尔。
数字默认 exact。只有原话说“最多”“不超过”才用 at_most。不要从果位表猜测指令没有说的属性条件。
相对大小和相对颜色用 rank 排序，不编造阈值。每组分别编译。显式点名按原顺序填 ids，不加属性条件。
具备替补条件时，where 是首选条件，relax_where 是单独用来挑替补果的条件，不要合并成一个范围。
“留下 X，剩下全摘”，确定 X 编号后只填 exclude_ids，groups 使用 all 且 where 为空。
如果 X 是按高低、大小或成熟度描述的，使用表后面的排序索引。索引的第一个是最高、最大或最熟，最后一个相反。
只使用当前表里已有的编号。组里不用的列表写 []。下面是格式和规则示例。

“采四颗”
{"groups":[{"count":4,"mode":"exact","where":[],"rank":[],"ids":[],"relax_where":[]}],"exclude_ids":[]}
“摘两颗较大的，再摘一颗最矮的”
{"groups":[{"count":2,"mode":"exact","where":[],"rank":[{"field":"diameter_mm","direction":"desc"}],"ids":[],"relax_where":[]},{"count":1,"mode":"exact","where":[],"rank":[{"field":"height_m","direction":"asc"}],"ids":[],"relax_where":[]}],"exclude_ids":[]}
“摘两颗青的，数量不足就补熟的”
{"groups":[{"count":2,"mode":"exact","where":[{"field":"ripeness_score","op":"eq","value":0}],"rank":[],"ids":[],"relax_where":[{"field":"ripeness_score","op":"eq","value":2}]}],"exclude_ids":[]}
“6号和3号留在树上，其余收了”
{"groups":[{"count":"all","mode":"exact","where":[],"rank":[],"ids":[],"relax_where":[]}],"exclude_ids":["6","3"]}'''


def cases():
    rng = random.Random(5110000)
    for scene in range(5):
        diameter, height, ripeness = [50, 50, 58, 66, 66], [0.5, 0.6, 0.7, 0.8, 0.9], [0, 1, 1, 2, 2]
        for values in (diameter, height, ripeness):
            rng.shuffle(values)
        slots = [dict(id=str(i + 1), diameter_mm=diameter[i], height_m=height[i],
                      ripeness_score=ripeness[i], scarred=i == scene) for i in range(5)]
        for kind, text, expected in scene_cases(slots):
            yield scene, slots, kind, text, expected


def scene_cases(slots):
    attrs = {s['id']: s for s in slots}

    def attribute(queue, field):
        return [attrs[slot][field] for slot in queue]

    return (
        ('canonical', '摘三个。', lambda q, spec: len(q) == 3 and spec['groups'][0]['mode'] == 'exact'),
        ('canonical', '最多摘两个。', lambda q, spec: len(q) == 2 and spec['groups'][0]['mode'] == 'at_most'),
        ('canonical', '先摘4号再摘2号。', lambda q, spec: q == ['4', '2']),
        ('canonical', '只摘熟的，都摘完。', lambda q, spec: sorted(attribute(q, 'ripeness_score')) == [2, 2]),
        ('canonical', '有疤的别摘，剩下全摘。', lambda q, spec: sorted(q) == sorted(s['id'] for s in slots if not s['scarred'])),
        ('compound', '一个最大的和一个最小的。', lambda q, spec: attribute(q, 'diameter_mm') == [66, 50]),
        ('compound', '挑三个大的。', lambda q, spec: attribute(q, 'diameter_mm') == [66, 66, 58]),
        ('compound', '来三个熟的，不够就用半熟的凑。', lambda q, spec: attribute(q, 'ripeness_score') == [2, 2, 1]),
        ('compound', '最上边的留着，别的全摘。', lambda q, spec: sorted(attribute(q, 'height_m')) == [0.5, 0.6, 0.7, 0.8]),
    )


def memory_text(slots):
    order = {field + '_desc': [slot['id'] for slot in sorted(slots, key=lambda slot: -slot[field])]
             for field in ('height_m', 'diameter_mm', 'ripeness_score')}
    return f'果位表\n{json.dumps(slots)}\n由果位表计算的排序索引\n{json.dumps(order)}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    validator = Draft202012Validator(SPEC_SCHEMA)
    engine = LLM(model=str(args.model), max_model_len=2048, gpu_memory_utilization=0.55,
                 enforce_eager=True, limit_mm_per_prompt={'image': 0, 'video': 0})
    sampling = SamplingParams(temperature=0, max_tokens=512,
                              structured_outputs=StructuredOutputsParams(json=SPEC_SCHEMA))
    examples = list(cases())[:args.limit]
    conversations = [[{'role': 'system', 'content': SYSTEM},
                      {'role': 'user', 'content': f'{memory_text(slots)}\n指令\n{text}'}]
                     for _, slots, _, text, _ in examples]
    results = engine.chat(conversations, sampling_params=sampling, use_tqdm=False)
    totals, passed = Counter(), Counter()
    with args.out.open('x') as records:
        for (scene, slots, kind, text, expected), result in zip(examples, results, strict=True):
            raw = result.outputs[0].text
            row = dict(scene=scene, kind=kind, instruction=text, raw=raw, passed=False)
            try:
                spec = json.loads(raw)
                validator.validate(spec)
                queue, deficits = solve(spec, slots)
                row.update(queue=queue, deficits=deficits, passed=bool(expected(queue, spec)))
            except (ValueError, KeyError, TypeError, ValidationError) as error:
                row['error'] = str(error)
            totals[kind] += 1
            passed[kind] += int(row['passed'])
            records.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps({group: {'passed': passed[group], 'total': n} for group, n in totals.items()}))


if __name__ == '__main__':
    main()

"""Validated language compilation at task boundaries."""

import json
import math
import re
import time

from jsonschema import Draft202012Validator

from harness.specification import SPEC_SCHEMA, solve
from q1_smoke import SYSTEM, memory_text


COMPILER_SYSTEM = SYSTEM + '''
全局禁令必须作用于每一组。例如“先摘两个熟的，再摘一个最大的，有疤的别摘”，
第一组 where 同时包含 ripeness_score eq 2 和 scarred eq false，
第二组 where 包含 scarred eq false，rank 是 diameter_mm desc。
两组的 relax_where 都是 []。只有明确说“不够就”“不足时用”才填 relax_where。
若允许替补，替补也必须遵守全局禁令。不要将“别摘”“不要”的条件放在 relax_where 里。
原话点名 Apple_001 或 1号时，把对应果位表 ID 原样写入 ids。
不要把该果位的直径、高度或成熟度当成它的 ID。
例如“先随便摘一个，再摘 Apple_001”，第一组的 ids 留空，第二组 ids 为 ["Apple_001"]，where 为空。
“摘一个青的”的数量必须是 1，只能用 ripeness_score eq 0。即使当前果位表没有青果，
也保留该条件，让 Harness 报缺额。半熟和熟果同理。只有用户明确授权时才替补。
'''


class CompilationError(ValueError):
    pass


def named_slots(instruction, slots):
    references = re.finditer(
        r'(?<![A-Za-z0-9_])Apple_(\d{1,3})(?![A-Za-z0-9_])|(?<!\d)(\d{1,3})\s*号',
        instruction, re.I)
    ids = {slot['id'] for slot in slots}
    includes, excludes = [], []
    for match in references:
        number = int(match[1] or match[2])
        candidates = (f'Apple_{number:03d}', str(number))
        slot = next((candidate for candidate in candidates if candidate in ids), None)
        if slot is None:
            raise CompilationError(f'果位 {match[0]} 不在当前可采果位表中')
        clause_start = max(instruction.rfind(separator, 0, match.start()) for separator in '，,。；;')
        prefix = instruction[clause_start+1:match.start()]
        suffix = instruction[match.end():]
        excluded = re.search(r'(?:别摘|不要摘|不摘|留下|保留)\s*$', prefix) or re.match(
            r'\s*(?:留着|留下|保留|先?别动|别摘|不要摘|不摘)', suffix)
        (excludes if excluded else includes).append(slot)
    return includes, excludes


def compile_messages(instruction, slots):
    return [{'role':'system', 'content': COMPILER_SYSTEM},
            {'role':'user', 'content': memory_text(slots) + '\n指令\n' + instruction}]


def validate_spec(raw, slots, instruction=''):
    # Bound parsing, then check shape, types, IDs, predicate domains and solvability.
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > 16384:
        raise CompilationError('Compiler output exceeds the JSON limit')
    try:
        spec = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        Draft202012Validator(SPEC_SCHEMA).validate(spec)
        ids = [slot['id'] for slot in slots]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate observed IDs')
        for group in spec['groups']:
            if isinstance(group['count'], bool):
                raise ValueError('Boolean count')
            if len(set(group['ids'])) != len(group['ids']):
                raise ValueError('Repeated explicit ID')
            for predicate in group['where'] + group['relax_where']:
                field, value, op = predicate['field'], predicate['value'], predicate['op']
                if field == 'scarred':
                    if type(value) is not bool or op != 'eq':
                        raise ValueError('Invalid defect predicate')
                elif type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError('Non-finite or non-numeric predicate')
                elif field == 'ripeness_score' and value not in (0, 1, 2):
                    raise ValueError('Invalid ripeness')
                elif field == 'diameter_mm' and not 0 < value <= 200:
                    raise ValueError('Invalid diameter')
        solve(spec, slots)
        semantic_errors = []
        literal_spec = instruction_template(instruction, slots)
        if literal_spec is not None and spec != literal_spec:
            semantic_errors.append(
                '原指令已指定数量和选果条件，请保留并输出以下规约：'
                + json.dumps(literal_spec,ensure_ascii=False))
        includes, excludes = named_slots(instruction, slots)
        named_order = [id for group in spec['groups'] for id in group['ids'] if id in includes]
        if named_order != list(dict.fromkeys(includes)):
            semantic_errors.append('点名果位必须按原指令顺序写入相应组的 ids，不可改为属性过滤')
        if not set(excludes) <= set(spec['exclude_ids']):
            semantic_errors.append('明确要求保留的点名果位必须写入 exclude_ids')
        rejects_scars = re.search(r'(有疤|带疤|有疤痕).{0,3}(别摘|不要|不摘|不采)', instruction)
        if rejects_scars:
            forbidden = {slot['id'] for slot in slots if slot['scarred'] is True}
            excluded = forbidden and forbidden <= set(spec['exclude_ids'])
            required = dict(field='scarred', op='eq', value=False)
            for group in spec['groups']:
                if not excluded and (required not in group['where'] or
                        group['relax_where'] and required not in group['relax_where']):
                    semantic_errors.append('全局禁止摘疤痕果，必须在每组 where 及已有的 relax_where 中加入 scarred eq false')
                    break
        if re.search(r'最大|最小|较大|较小', instruction) and not re.search(r'毫米|mm', instruction, re.I):
            if any(clause['field']=='diameter_mm'
                   for group in spec['groups'] for clause in group['where'] + group['relax_where']):
                semantic_errors.append('相对大小只能用 rank，原指令没有直径阈值，删除 diameter_mm 过滤条件')
        if semantic_errors:
            raise ValueError('。'.join(semantic_errors))
    except Exception as error:
        raise CompilationError(str(error)) from error
    return spec


def count_template(text):
    match = re.fullmatch(
        r'\s*(?:请|帮我)?\s*(最多|至多|不超过|只)?\s*(?:摘|采(?:摘)?|挑|要)\s*'
        r'([一二两三四五六1-6])(?:个|颗)?(?:(青|半熟|熟透|熟)(?:色)?(?:苹果|果|的)?)?[。！!]?\s*',
        text)
    if match is None:
        return None
    count = dict(zip('一二两三四五六', (1,2,2,3,4,5,6))).get(match[2])
    count = int(match[2]) if count is None else count
    levels = {'青':0,'半熟':1,'熟透':2,'熟':2}
    where = [] if match[3] is None else [dict(field='ripeness_score',op='eq',value=levels[match[3]])]
    mode = 'at_most' if match[1] in ('最多','至多','不超过') else 'exact'
    return {'groups': [dict(count=count, mode=mode, where=where, rank=[], ids=[], relax_where=[])],
            'exclude_ids': []}


def instruction_template(text, slots):
    """Translate only fully matched count and ordered slot requests."""
    keep_height = re.fullmatch(
        r'\s*(最上面|最下面|最高|最低)(?:的|那颗)?(?:别动|留着|别摘|保留)[，,]\s*'
        r'(?:剩下|其余|其他)(?:的)?(?:全|都)摘(?:完|掉|了)?[。！!]?\s*', text)
    if keep_height:
        visible = [slot for slot in slots if slot['height_m'] is not None]
        if slots and not visible:
            return None
        pick_lowest = keep_height[1] in ('最下面','最低')
        reserved = min(visible,key=lambda slot: (
            slot['height_m'] if pick_lowest else -slot['height_m'], slot['id'])) if visible else None
        return dict(groups=[dict(count='all',mode='exact',where=[],rank=[],ids=[],relax_where=[])],
                    exclude_ids=[reserved['id']] if reserved else [])
    clauses = re.split(r'[，,]\s*(?:再|然后|接着)\s*', text.strip(), maxsplit=1)
    groups = []
    for clause in clauses:
        clause = re.sub(r'^\s*(?:先\s*)?(?:随便\s*)?', '', clause)
        if parsed := count_template(clause):
            groups.extend(parsed['groups'])
            continue
        if re.fullmatch(r'\s*(?:只)?(?:摘|采(?:摘)?|挑|要)\s*(?:Apple_\d{1,3}|\d{1,3}\s*号)[。！!]?\s*',
                        clause,re.I):
            includes, _ = named_slots(clause,slots)
            groups.append(dict(count=1, mode='exact', where=[], rank=[], ids=includes, relax_where=[]))
            continue
        return None
    return dict(groups=groups, exclude_ids=[])


class Compiler:
    def __init__(self, backend):
        self.backend = backend
        self.calls = []

    def compile(self, instruction, slots):
        try:
            named_slots(instruction, slots)
        except CompilationError as error:
            self.calls.append(dict(kind='rejected_reference', instruction=instruction, error=str(error)))
            raise
        messages = compile_messages(instruction, slots)
        errors = []
        for attempt in range(2):
            started = time.monotonic()
            try:
                raw = self.backend.generate(messages, SPEC_SCHEMA)
            except Exception as error:
                self.calls.append(dict(kind='compile', instruction=instruction, error=str(error),
                                       seconds=time.monotonic()-started))
                raise CompilationError('Model call failed') from error
            call = dict(kind='compile', instruction=instruction, raw=raw, attempt=attempt,
                        seconds=round(time.monotonic()-started, 3))
            self.calls.append(call)
            try:
                spec = validate_spec(raw, slots, instruction)
                call['valid'] = True
                return spec
            except CompilationError as error:
                errors.append(str(error))
                call.update(valid=False, error=str(error))
                messages += [{'role':'assistant', 'content':raw[:8000]},
                             {'role':'user', 'content':'校验失败，请修正。' + str(error)[:1200]}]
        fallback = instruction_template(instruction, slots)
        if fallback:
            self.calls.append(dict(kind='template_fallback', instruction=instruction))
            return validate_spec(json.dumps(fallback), slots)
        raise CompilationError('; '.join(errors))

    def arbitrate(self, target, evidence):
        schema = {'type':'object','properties':{'vacant':{'type':['boolean','null']}},
                  'required':['vacant'],'additionalProperties':False}
        messages = [{'role':'system','content':
            '核对果位是否空缺。仅当复扫证据明确确认该果位空缺时 vacant=true，明确仍在则 false，证据不足则 null。'},
            {'role':'user','content':json.dumps(dict(target=target, evidence=evidence), ensure_ascii=False)}]
        try:
            raw = self.backend.generate(messages, schema)
            self.calls.append(dict(kind='arbitrate', target=target, raw=raw))
            result=json.loads(raw)
            Draft202012Validator(schema).validate(result)
        except Exception as error:
            raise CompilationError('Invalid arbitration response') from error
        return result['vacant']


class QwenBackend:
    def __init__(self, model, memory_fraction=.36):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        self.params, self.structured = SamplingParams, StructuredOutputsParams
        self.engine = LLM(model=str(model), max_model_len=4096, gpu_memory_utilization=memory_fraction,
                          enforce_eager=True, max_num_seqs=4, limit_mm_per_prompt={'image':0,'video':0})

    def generate(self, messages, schema):
        params = self.params(temperature=0, max_tokens=768,
                             structured_outputs=self.structured(json=schema))
        return self.engine.chat([messages], sampling_params=params, use_tqdm=False)[0].outputs[0].text

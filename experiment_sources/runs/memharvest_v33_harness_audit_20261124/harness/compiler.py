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
'''


class CompilationError(ValueError):
    pass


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
    match = re.fullmatch(r'\s*(最多)?摘([一二两三四五六1-6])(?:个|颗)?[。！!]?\s*', text)
    if match is None:
        return None
    count = dict(zip('一二两三四五六', (1,2,2,3,4,5,6))).get(match[2])
    count = int(match[2]) if count is None else count
    return {'groups': [dict(count=count, mode='at_most' if match[1] else 'exact',
                           where=[], rank=[], ids=[], relax_where=[])], 'exclude_ids': []}


class Compiler:
    def __init__(self, backend):
        self.backend = backend
        self.calls = []

    def compile(self, instruction, slots):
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
        fallback = count_template(instruction)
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

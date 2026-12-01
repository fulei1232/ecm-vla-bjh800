"""Validated language compilation at task boundaries."""

import base64
import json
from pathlib import Path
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
“一颗都别摘”“这棵先完全不采”“打住”“后面停止采摘”表示零采摘，count 必须是 0。
“封顶”“顶多”“零到两颗”表达上限，使用 at_most；“起步”“底线”“至少”“不能少于”表达下限，
按给出的最小数量执行，使用 exact。原话要全部时 count 写 "all"。
区分直径的闭区间、包含边界和严格大于。若指令清楚写“端点也算”，必须用 ge / le。
点名的执行次序以“先、再、最后、第几颗”为准。提及顺序可以与采摘顺序不同。
'''


class CompilationError(ValueError):
    pass


STOP_CLAUSE = re.compile(
    r'(?:今天|从现在起|接下来|后面|后头|往后|暂时|这一棵|这棵|这棵树|先|就|完全|果子|树上的果|枝上的|剩下的果|剩下的|'
    r'剩余的|忽然想起来|那就|全|都)*'
    r'(?:停手|收手|打住|到此为止|停(?:止)?(?:采摘|采果)|暂停(?:一下|采摘|采果)?|'
    r'别(?:再|继续)?(?:采摘|采果|采|摘)(?:了)?|'
    r'别开工|不(?:用|需要)?(?:摘|采)(?:了)?|把手收回去|啥都别拿|什么都不要摘|全别碰|'
    r'留(?:在)?树上|保留|(?:一[个颗枚](?:果子?)?)(?:都|也)?(?:别|不要)(?:再)?(?:摘|动|拿|碰)?|'
    r'不要再(?:摘|采)(?:了)?|到这儿吧|'
    r'下一颗(?:暂时)?不要了|就到这里)'
)
STOP_CONTEXT = {
    '等一下', '等我下一句', '换主意了', '篮子保持空着', '手先收回去',
    '缓一下', '先等着', '改主意', '果子原样留着', '等等', '我先改个主意',
}
IN_PROGRESS_STOP_CONTEXT = re.compile(
    r'(?:先)?(?:放好|放稳|放下)(?:手[里上](?:的)?)?这一?[颗个]|'
    r'(?:当前|手上|手里)?这一?[颗个](?:放好|放稳|结束)就(?:停|结束|收手)|就收这一?[颗个]'
)


def stop_request(text, *, after_pick=False):
    clauses = [clause.strip() for clause in re.split(r'[。！？!?，,；;：:]', text)
               if clause.strip()]
    matches = [STOP_CLAUSE.fullmatch(clause) is not None for clause in clauses]
    return any(matches) and all(
        stop or clause in STOP_CONTEXT or (after_pick and IN_PROGRESS_STOP_CONTEXT.fullmatch(clause))
        for clause, stop in zip(clauses, matches, strict=True)
    )


def empty_pick():
    return dict(groups=[dict(count=0, mode='exact', where=[], rank=[], ids=[], relax_where=[])], exclude_ids=[])


CHINESE_DIGITS = dict(zip('零一二三四五六七八九', range(10))) | {'两':2, '俩':2, '〇':0}
NUMBER = r'[0-9]{1,3}|[零〇一二两俩三四五六七八九十]+'
SLOT_REF = re.compile(
    rf'(?<![A-Za-z0-9_])Apple_(\d{{1,3}})(?![A-Za-z0-9_])|(?<!\d)({NUMBER})\s*号(?:位)?', re.I
)
SLOT_JOIN = re.compile(r'\s*(?:和|及|以及|与|跟|、|还有)\s*')
KEEP_SUFFIX = re.compile(
    r'^\s*(?:这两颗|这俩|这两个)?\s*(?:都|就|也|一律)?\s*(?:给我|请)?\s*(?:先)?\s*'
    r'(?:留(?:下(?:来)?|着|(?:在)?(?:树上|枝头|原位|原处))|留(?=$|[，。；,])|保留|排除(?:掉)?|'
    r'别动|别碰|不碰|别摘|不许动|不采|不要摘|不摘)'
)
PICK_ALL = re.compile(
    r'(?:全(?:部)?|统统|通通|照|都|一律|一个不剩地?)(?:能采|给我)?(?:摘|采|收|拿|装|要|进篮)|'
    r'摘光|摘空|收光|收齐|收干净|清空|摘完|收完|一[个颗]不落|一[个颗]不剩|能采都采|'
    r'一[个颗](?:达标的)?也别(?:落|漏)'
)


def number_value(text):
    if text.isdecimal():
        return int(text)
    if '十' in text:
        tens, _, units = text.partition('十')
        return 10*CHINESE_DIGITS.get(tens,1) + CHINESE_DIGITS.get(units,0)
    return int(''.join(str(CHINESE_DIGITS[char]) for char in text))


def named_rank(prefix, suffix):
    first = re.search(r'(?:第一[颗个]|头一[颗个]|先|排在前面)(?:的(?:是)?)?(?:给我)?(?:摘|采|处理)?\s*$',prefix)
    later = re.search(r'(?:第二颗|接着|然后|随后|再|最后|排在后面)(?:的(?:是)?)?(?:才)?(?:摘|采|处理)?\s*$',prefix)
    if first or re.match(r'\s*(?:先(?:摘|处理)?|作为第一颗|第一|是前一颗|在前|开始|打头|(?:得)?头一)',suffix):
        return 0
    if later or re.match(
        r'\s*(?:留到最后|放后头|放第二|(?:得)?第二|作为第二颗|(?:安排|排|放)在第二|'
        r'是后一颗|最后|后(?:摘|[，。；,、]|$)|紧跟着)',suffix
    ):
        return 1
    return None


def named_slots(instruction, slots):
    references = list(SLOT_REF.finditer(instruction))
    ids = {slot['id'] for slot in slots}
    includes, excludes, priorities = [], [], {}
    left = 0
    for index, match in enumerate(references):
        number = number_value(match[1] or match[2])
        candidates = (f'Apple_{number:03d}', str(number))
        slot = next((candidate for candidate in candidates if candidate in ids), None)
        if slot is None:
            raise CompilationError(f'果位 {match[0]} 不在当前可采果位表中')
        if index and not SLOT_JOIN.fullmatch(instruction[references[index-1].end():match.start()]):
            left = index
        right = index
        while right+1 < len(references) and SLOT_JOIN.fullmatch(
            instruction[references[right].end():references[right+1].start()]
        ):
            right += 1
        prefix = re.split(r'[，,。；;：:]',instruction[:references[left].start()])[-1]
        suffix = instruction[references[right].end():]
        exclusion = KEEP_SUFFIX.match(suffix) or re.search(
            r'(?:别(?:摘|采)|不要(?:摘|采)|不(?:摘|采)|留下|保留|排除)\s*$',prefix
        )
        if re.search(r'(?:除了|除去)\s*$',prefix) and re.search(
            r'(?:外|全|都|统统|其余|剩下|其他)',suffix
        ):
            exclusion = True
        if exclusion:
            excludes.append(slot)
            continue
        includes.append(slot)
        individual_start = references[index-1].end() if index else 0
        individual_prefix = re.split(r'[，,。；;：:、]',instruction[individual_start:match.start()])[-1]
        rank = named_rank(individual_prefix,instruction[match.end():])
        if rank is not None:
            priorities[slot] = rank
    includes = list(dict.fromkeys(includes))
    excludes = list(dict.fromkeys(excludes))
    if len(includes) == 2 and priorities:
        other = {0:1, 1:0}
        if len(priorities) == 1:
            known_rank = next(iter(priorities.values()))
            priorities.setdefault(next(id for id in includes if id not in priorities),other[known_rank])
        if set(priorities.values()) == {0,1}:
            includes.sort(key=priorities.__getitem__)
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


def single_group(count, *, mode='exact', where=(), rank=(), ids=(), relax_where=(), exclude_ids=()):
    return dict(groups=[dict(count=count,mode=mode,where=list(where),rank=list(rank),
                             ids=list(ids),relax_where=list(relax_where))],
                exclude_ids=list(exclude_ids))


def qualified_template(text, slots):
    def predicate(field,op,value):
        return dict(field=field,op=op,value=value)

    def sort_by(field,direction):
        return dict(field=field,direction=direction)

    includes, excludes = named_slots(text,slots)
    all_fruit = PICK_ALL.search(text)
    remainder = re.search(r'其[余他它]|剩下|余下|别的|除此之外|除了|除.+外',text)
    scars = re.search(r'疤|伤痕|斑点',text)
    maturity = re.search(r'青(?:果|色|苹果|的)|未熟|半熟|熟透|完熟|全熟|熟果|红透',text)
    dimensions = re.search(r'直径|果径|毫米|\bmm\b|大小|最[大小]|个头',text,re.I)
    additional = re.search(r'随后|然后|接着|再摘|再采|不足就|不够就|具体顺序|最多|上限',text)
    if all_fruit and remainder and excludes and not includes and not (maturity or dimensions or scars or additional):
        return single_group('all',exclude_ids=excludes)
    if len(includes)==1 and not excludes and not (maturity or dimensions or scars) and re.search(
        r'(?:先|第一颗|头一颗)(?:随意|随便|随你|[^，。；]{0,8}不指定)|打头的你挑个别的',text
    ) and re.search(r'再|下一颗|第二颗|随后',text) and not re.search(r'额外|另外|再加|加一|其余|还要',text):
        return dict(groups=[single_group(1)['groups'][0],single_group(1,ids=includes)['groups'][0]],
                    exclude_ids=[])
    if len(includes)==2 and not excludes and not (maturity or dimensions or scars) and not re.search(
        r'额外|另外|随便|再加|加一|剩下|其余|还要',text
    ) and re.search(
        r'留到最后|放后头|作为第二颗|是后一颗|第一颗摘|排在(?:前|后)面|只(?:收|摘)这两颗|'
        r'实际开摘时|只想要.+开始|^说的是.+先摘\s*Apple_.+再摘|第二[个颗]摘|打头|(?:安排|排|放)在第二',text
    ):
        return single_group(2,ids=includes)

    keeping = re.search(r'别动|别摘|留(?:着|下|(?:在)?(?:树上|原位))|保留|除了',text)
    if all_fruit and keeping and (remainder or '只保留' in text) and not (
        includes or excludes or maturity or dimensions or scars or additional
    ):
        top = re.search(r'最上(?:面|头)|最高|最顶上|顶端|高度第一名',text)
        bottom = re.search(r'最下(?:面|头)|最矮|最低|高度垫底|最靠下',text)
        if top or bottom:
            visible=[s for s in slots if s['height_m'] is not None]
            ordered=sorted(visible,key=lambda s:(s['height_m'] if bottom else -s['height_m'],s['id']))
            return single_group('all',exclude_ids=[ordered[0]['id']] if ordered else [])
    size_range = re.search(rf'({NUMBER})\s*(?:到|至|～|~|–)\s*({NUMBER})\s*(?:毫米|mm)',text,re.I)
    if size_range and not (includes or excludes or maturity or scars or additional) and re.search(
        r'(?:两端|端点|两头)(?:的数|的值)?(?:也|都)(?:算|收|要|包含)',text
    ) and not re.search(rf'(?:{NUMBER})\s*(?:个|颗|枚|只)|别摘|别收|不收|不要',text):
        low,high = map(number_value,size_range.groups())
        if low <= high:
            return single_group('all',where=[predicate('diameter_mm','ge',low),predicate('diameter_mm','le',high)])
    unbounded_diameter = dimensions and re.search(r'严格大于|卡线定在',text) and not re.search(
        r'(?:[0-9]+|[一二两俩三四五六])\s*(?:个|颗|枚|只)',text
    )
    if (all_fruit or unbounded_diameter) and not includes and not excludes:
        no_ripe = re.search(r'(?:全熟|熟透|完熟)[^，。；]{0,14}(?:排除|不许动|留(?:在)?树上|留下|别摘|这回不要)|'
                            r'除(?:熟透|完熟)果外|没到熟透',text)
        both_unripe = re.search(r'青(?:果|的)?(?:和|跟|加|及|、)半熟(?:果|的)?',text)
        if not (dimensions or scars or additional) and (
            no_ripe or both_unripe and not KEEP_SUFFIX.match(text[both_unripe.end():])
        ):
            return single_group('all',where=[predicate('ripeness_score','lt',2)])
        ripe_only = re.search(
            r'完全成熟(?:的)?|(?:只收|只要)完熟|(?:全红熟透|熟透|完熟)[^，。；]{0,10}'
            r'(?:摘完|摘光|全拿|全收|统统摘|一个不剩)|熟透的[，,]能摘的一个都别落',text)
        if ripe_only and not (dimensions or scars or additional):
            return single_group('all',where=[predicate('ripeness_score','eq',2)])
        if not (maturity or dimensions or additional) and re.search(
            r'无疤|没疤|(?:带疤|有疤|疤痕果)[^，。；]{0,14}(?:别动|留着|先放着|不用|排除)',text
        ):
            return single_group('all',where=[predicate('scarred','eq',False)])
        matches = re.findall(rf'({NUMBER})\s*(?:毫米|mm)',text,re.I)
        values = {number_value(value) for value in matches}
        numeric_text = re.sub(r'一[个颗](?:不落|不剩|(?:达标的)?也别(?:落(?:下)?|漏))', '', text)
        numeric_values = {number_value(value) for value in re.findall(NUMBER,numeric_text)}
        if len(values)==1 and numeric_values==values and not (maturity or scars or additional):
            value = next(iter(values))
            if re.search(r'严格大于|(?<!不)大于|(?<!不)大过|(?<!不)超|过了|比.+还粗|整的不(?:要|拿)|等于.+留着',text):
                return single_group('all',where=[predicate('diameter_mm','gt',value)])
            if re.search(r'起步|及以上|不小于|直径够|达到|够这条线|不低|等于.+也采',text):
                return single_group('all',where=[predicate('diameter_mm','ge',value)])
        if not (maturity or dimensions or scars or keeping) and re.search(
            r'从(?:低|最矮|最低|树下边|下往上)|高度升序|逐个往上|一路往上|越高的越往后|俯身能到',text
        ):
            return single_group('all',rank=[sort_by('height_m','asc')])
        if not (maturity or dimensions or scars or keeping) and re.search(
            r'从(?:高|顶上|上往下)|高度降序|高处在前|依次往低|逐层降低',text
        ):
            return single_group('all',rank=[sort_by('height_m','desc')])

    top_size = re.search(r'(?:个头|直径|果径)(?:排)?前([一二两三四五六1-6])名',text)
    if top_size and not (includes or excludes or scars or maturity or additional):
        return single_group(number_value(top_size[1]),rank=[sort_by('diameter_mm','desc')])
    if re.search(r'剩下|剩余|还在树上',text) and re.search(
        r'直径第一|果径最大|个头冠军|最大的|最大号',text
    ) and re.search(r'一[个颗枚只]|只摘|只收|就取|那个|那枚',text) and not (
        includes or excludes or scars or maturity or re.search(r'不少于|至少|全摘|都摘',text)
    ):
        return single_group(1,rank=[sort_by('diameter_mm','desc')])
    count_match = re.search(r'([一二两俩三四五六1-6])\s*(?:个|颗|枚|只)',text)
    if not count_match or includes or excludes or scars:
        return None
    count = number_value(count_match[1])
    if not dimensions and re.search(r'熟透|完熟|全熟|熟果|优先熟的',text) and '半熟' in text and re.search(
        r'不够|不足|凑不齐|凑不满|差额|缺口|少了|少几颗|差的|还差|补数',text
    ) and re.search(r'补|顶上|接着找',text) and not re.search(
        r'别用|不要用|别代换|不要拿|不允许|不得|不用|青果|青的|半熟优先',text
    ):
        return single_group(count,where=[predicate('ripeness_score','eq',2)],
                            relax_where=[predicate('ripeness_score','eq',1)])
    if not dimensions and re.search(r'熟透|完熟|全熟',text) and re.search(
        r'缺的别代换|别用半熟凑数|缺的别替补|就报差几个|缺多少报多少|凑不齐就空着',text
    ) and not re.search(r'接着|再摘|另加|随后',text):
        return single_group(count,where=[predicate('ripeness_score','eq',2)])
    if re.search(r'青(?:果|苹果|的)|未熟那档',text) and re.search(
        r'最大|最粗|果径第一名|个头最占优势|个头头名',text
    ) and not re.search(r'熟透|完熟|半熟|红透|毫米|mm|接着|然后|再摘',text,re.I):
        return single_group(count,where=[predicate('ripeness_score','eq',0)],rank=[sort_by('diameter_mm','desc')])
    if re.search(r'青(?:果|苹果|的)',text) and re.search(r'没有就算了|没有就不用|有就摘',text) and not (
        dimensions or re.search(r'半熟|熟透|再摘|接着',text)
    ):
        return single_group(count,mode='at_most',where=[predicate('ripeness_score','eq',0)])
    if not dimensions and re.search(r'熟透|完熟|红透',text) and re.search(
        r'最多|顶多|封顶|上限|零到|别超过',text
    ) and not re.search(r'半熟|青果|不够就|接着|再摘',text):
        return single_group(count,mode='at_most',where=[predicate('ripeness_score','eq',2)])
    return None


def instruction_template(text, slots):
    """Apply unambiguous count, order and filtering constraints."""
    if stop_request(text):
        return empty_pick()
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
        if re.fullmatch(rf'\s*(?:只)?(?:摘|采(?:摘)?|挑|要)\s*(?:Apple_\d{{1,3}}|(?:{NUMBER})\s*号(?:位)?)[。！!]?\s*',
                        clause,re.I):
            includes, _ = named_slots(clause,slots)
            groups.append(dict(count=1, mode='exact', where=[], rank=[], ids=includes, relax_where=[]))
            continue
        return qualified_template(text, slots)
    return dict(groups=groups, exclude_ids=[])


class Compiler:
    def __init__(self, backend):
        self.backend = backend
        self.calls = []

    def compile(self, instruction, slots, *, after_pick=False):
        if stop_request(instruction, after_pick=after_pick):
            self.calls.append(dict(kind='stop_command', instruction=instruction))
            return empty_pick()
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

    def inspect_defects(self, crops_by_id, instruction=''):
        """Single multi-image VLM query over frozen fruit crops for T2 defect/scar QA."""
        if not crops_by_id:
            return {}
        expected_ids = sorted(crops_by_id)
        schema = {
            'type': 'object',
            'properties': {
                'defects': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'id': {'type': 'string', 'enum': expected_ids},
                            'scarred': {'type': 'boolean'},
                            'note': {'type': 'string'},
                        },
                        'required': ['id', 'scarred', 'note'],
                        'additionalProperties': False,
                    },
                },
            },
            'required': ['defects'],
            'additionalProperties': False,
        }
        content = [{
            'type': 'text',
            'text': (
                '请检查下列每个果位的高清裁剪图，逐个判断果面是否存在明显疤痕/伤斑（scarred=true/false），'
                f'并给出简短说明 note。必须覆盖全部果位：{", ".join(expected_ids)}。'
                + (f' 用户指令：{instruction}' if instruction else '')
            ),
        }]
        image_count = 0
        for slot_id in expected_ids:
            entry = crops_by_id[slot_id]
            url = _evidence_image_url(entry)
            content.append({'type': 'text', 'text': f'果位 {slot_id}：'})
            if url is not None:
                content.append({'type': 'image_url', 'image_url': {'url': url}})
                image_count += 1
        messages = [
            {'role': 'system', 'content': '你是果园采摘瑕疵品控员，只根据给定果位图像客观输出 JSON，不得遗漏或编造果位编号。'},
            {'role': 'user', 'content': content},
        ]
        last_error = None
        for attempt in range(2):
            started = time.monotonic()
            try:
                raw = self.backend.generate(messages, schema)
            except Exception as error:
                self.calls.append(dict(kind='inspect_defects', ids=expected_ids, images=image_count,
                                       error=str(error), seconds=round(time.monotonic() - started, 3)))
                raise CompilationError('Defect inspection call failed') from error
            call = dict(kind='inspect_defects', ids=expected_ids, images=image_count, attempt=attempt,
                        raw=raw, seconds=round(time.monotonic() - started, 3))
            self.calls.append(call)
            try:
                parsed = json.loads(raw)
                Draft202012Validator(schema).validate(parsed)
                by_id = {row['id']: dict(scarred=bool(row['scarred']), note=row['note']) for row in parsed['defects']}
                if set(by_id) != set(expected_ids) or len(parsed['defects']) != len(expected_ids):
                    raise ValueError(f'Expected exact IDs {expected_ids}, got {sorted(by_id)}')
                call['valid'] = True
                return by_id
            except Exception as error:
                last_error = error
                call.update(valid=False, error=str(error))
                messages = messages + [
                    {'role': 'assistant', 'content': raw[:4000]},
                    {'role': 'user', 'content': f'校验失败：{error}。请严格按 schema 返回全部 {len(expected_ids)} 个果位。'},
                ]
        raise CompilationError(f'Invalid defect inspection response: {last_error}')

    def arbitrate(self, target, evidence):
        schema = {'type':'object','properties':{'vacant':{'type':['boolean','null']}},
                  'required':['vacant'],'additionalProperties':False}
        images, sanitized = _extract_arbitration_media(target, evidence)
        if images:
            user_content = [
                {'type': 'text', 'text': json.dumps(dict(target=target, evidence=sanitized), ensure_ascii=False)},
            ]
            for label, url in images:
                user_content.append({'type': 'text', 'text': label})
                user_content.append({'type': 'image_url', 'image_url': {'url': url}})
        else:
            user_content = json.dumps(dict(target=target, evidence=evidence), ensure_ascii=False)
        messages = [{'role':'system','content':
            '核对果位是否空缺。仅当复扫证据明确确认该果位空缺时 vacant=true，明确仍在则 false，证据不足则 null。'},
            {'role':'user','content':user_content}]
        try:
            raw = self.backend.generate(messages, schema)
            self.calls.append(dict(kind='arbitrate', target=target, images=len(images), raw=raw))
            result=json.loads(raw)
            Draft202012Validator(schema).validate(result)
        except Exception as error:
            raise CompilationError('Invalid arbitration response') from error
        return result['vacant']

    def diagnose_failure(self, target, telemetry, images):
        """Bounded event-triggered diagnosis; never emits joint commands or new skills."""
        schema = {'type': 'object', 'properties': {
            'cause': {'type': 'string', 'enum': ['stalled', 'occluded', 'empty_grasp',
                'target_lost', 'contact_without_detach', 'slip', 'uncertain']},
            'action': {'type': 'string', 'enum': ['continue', 'reobserve_retry', 'stop']},
            'note': {'type': 'string', 'maxLength': 240}},
            'required': ['cause', 'action', 'note'], 'additionalProperties': False}
        content = [{'type': 'text', 'text': json.dumps(
            dict(target=target, telemetry=telemetry), ensure_ascii=False)}]
        for label, url in images:
            content += [{'type': 'text', 'text': label},
                        {'type': 'image_url', 'image_url': {'url': url}}]
        messages = [{'role': 'system', 'content':
            '你是采摘执行诊断员。根据前后环境相机、腕部相机和传感器记录判断失败原因。'
            '只能选 continue（仍有明确进展）、reobserve_retry（空手回位后重新检测同一目标再试）或 stop。'
            '夹爪有接触时不可选择回位重试。证据不足标为 uncertain。'
            'receipts 是已经成立的传感器回执，不能用单帧图像推翻。'
            'detach_confirmed=true 或 phase=transport/return 表示已确认脱离，禁止再诊断 contact_without_detach。'
            'last_progress 图像是历史参考，current 图像才是当前状态；已脱离不等于已经入篮。'
            '不输出关节、位移、换角度等新动作；不可更换目标、数量或宣布成功。只输出 JSON。'},
            {'role': 'user', 'content': content}]
        started = time.monotonic()
        call = dict(kind='diagnose_failure', target=target, images=len(images), telemetry=telemetry)
        self.calls.append(call)
        try:
            raw = self.backend.generate(messages, schema)
            call['raw'] = raw
            if not isinstance(raw, str) or len(raw) > 4096:
                raise ValueError('Oversized diagnosis')
            parsed = json.loads(raw)
            Draft202012Validator(schema).validate(parsed)
            detached = telemetry.get('receipts', {}).get('detach_confirmed') or telemetry.get('phase') in ('transport','return')
            if detached and parsed['cause'] == 'contact_without_detach':
                raise ValueError('Diagnosis contradicts confirmed detachment receipt')
            call['valid'] = True
            return parsed
        except Exception as error:
            call.update(valid=False, error=str(error))
            raise CompilationError('Invalid recovery diagnosis: '+str(error)) from error
        finally:
            call['seconds'] = round(time.monotonic() - started, 3)


def needs_defect_inspection(instruction):
    return bool(re.search(r'疤|伤痕|斑点|瑕疵|坏果|烂果|虫眼|scar|blemish|defect', instruction or '', re.I))


def _evidence_image_url(entry):
    if isinstance(entry, str):
        if entry.startswith('data:image/'):
            return entry
        path = Path(entry)
        if len(entry) < 512 and path.is_file():
            b64 = base64.b64encode(path.read_bytes()).decode('ascii')
            return f'data:image/png;base64,{b64}'
        return f'data:image/png;base64,{entry}'
    if isinstance(entry, dict):
        if b64 := entry.get('crop_b64') or entry.get('evidence_crop_b64'):
            return b64 if b64.startswith('data:image/') else f'data:image/png;base64,{b64}'
        if path_str := entry.get('crop_path') or entry.get('evidence_crop_path'):
            path = Path(path_str)
            if path.is_file():
                b64 = base64.b64encode(path.read_bytes()).decode('ascii')
                return f'data:image/png;base64,{b64}'
    return None


def _extract_arbitration_media(target, evidence):
    images = []
    if not isinstance(evidence, dict):
        return images, evidence

    def strip_b64(obj):
        if isinstance(obj, dict):
            return {k: strip_b64(v) for k, v in obj.items()
                    if not k.endswith('_b64') and k != 'crop_b64'}
        if isinstance(obj, list):
            return [strip_b64(v) for v in obj]
        return obj

    target_ev = evidence.get(target) if isinstance(evidence.get(target), dict) else evidence
    for key, label in (('before_crop_b64', f'{target} 采前裁剪图'),
                       ('before_crop_path', f'{target} 采前裁剪图'),
                       ('crop_b64', f'{target} 复扫裁剪图'),
                       ('crop_path', f'{target} 复扫裁剪图'),
                       ('after_crop_b64', f'{target} 复扫裁剪图'),
                       ('after_crop_path', f'{target} 复扫裁剪图')):
        if key in target_ev and target_ev[key]:
            url = _evidence_image_url(target_ev[key])
            if url is not None and not any(existing_url == url for _, existing_url in images):
                images.append((label, url))
    return images, strip_b64(evidence)


class QwenBackend:
    def __init__(self, model, memory_fraction=.36, *, max_images=8, max_model_len=None):
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        self.params, self.structured = SamplingParams, StructuredOutputsParams
        self.max_images = int(max_images)
        model_len = int(max_model_len) if max_model_len is not None else (8192 if self.max_images > 0 else 4096)
        self.engine = LLM(model=str(model), max_model_len=model_len, gpu_memory_utilization=memory_fraction,
                          enforce_eager=True, max_num_seqs=4,
                          limit_mm_per_prompt={'image': self.max_images, 'video': 0})

    def generate(self, messages, schema):
        params = self.params(temperature=0, max_tokens=768,
                             structured_outputs=self.structured(json=schema))
        return self.engine.chat([messages], sampling_params=params, use_tqdm=False)[0].outputs[0].text

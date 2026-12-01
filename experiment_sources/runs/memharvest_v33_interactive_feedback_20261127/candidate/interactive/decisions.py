"""Human-readable, observable decisions; never model hidden reasoning or simulator truth."""

from datetime import datetime
import math


NODE_FIELDS = {'id','diameter_mm','ripeness_score','height_m','scarred','status','attempts','checkable_now','visible_ratio'}
LABELS = {
    'MEMORY_INITIALIZED': ('感知', '建立果实记忆'), 'COMPILING': ('理解', '解析采摘指令'),
    'SPEC_ACCEPTED': ('规划', '指令约束通过校验'), 'COMPILATION_REJECTED': ('规划', '指令未通过校验'),
    'GOAL_PLANNED': ('规划', '检查符合条件的候选果实'),
    'PICK_DISPATCHED': ('执行', '派发 VLA 采摘'), 'APPROACH_ID': ('执行', '核对接近的果实'),
    'GRASP_CLOSE': ('执行', '夹爪开始闭合'), 'HOLD_CONFIRMED': ('核验', '检测到稳定夹持'),
    'DETACH_CONFIRMED': ('核验', '确认果实已脱离'), 'HOLD_LOST': ('异常', '夹持丢失'),
    'HOLD_FAILED': ('异常', '未形成稳定夹持'), 'RELEASE': ('核验', '检测到释放动作'),
    'PROGRESS_STALLED': ('恢复', '进展不足，执行恢复决定'),
    'VLM_DIAGNOSIS_STARTED': ('诊断', 'VLM 正在检查图像与状态'),
    'RECOVERY_DIAGNOSIS': ('诊断', 'VLM 诊断与约束后的建议'),
    'TARGET_REOBSERVED': ('感知', '重新观测目标'), 'CLOSE_VETO': ('保护', '阻止错误目标闭合'),
    'CLOSE_REJECTED_BEFORE_EXECUTION': ('保护', '阻止不匹配的闭合动作'),
    'PLACEMENT_BLOCKED': ('保护', '放置条件未满足'), 'SKILL_TIMEOUT': ('异常', '技能执行超时'),
    'BASKET_CONFIRMED': ('核验', '入篮回执成立'), 'NO_BASKET_RECEIPT': ('核验', '尚无有效入篮回执'),
    'BASKET_LOAD_CONFIRMED': ('核验', '释放后称重稳定，确认落篮'),
    'AT_REST': ('执行', '确认机械臂回位'), 'SCAN': ('核验', '复查果位与果篮'),
    'VERDICT': ('核验', '本次采摘判定'), 'ARBITRATION': ('核验', 'VLM 辅助核验'),
    'BASKET_INCONSISTENT': ('异常', '果篮数量不一致'), 'EXECUTION_STOPPED': ('结束', '停止继续派发'),
    'INSTRUCTION_UPDATE': ('理解', '收到后续指令'), 'SETTLEMENT': ('结束', '任务结算'),
    'DEFECT_INSPECTION': ('感知', '完成外观缺陷检查'),
}
FIELDS = {'diameter_mm':'直径', 'ripeness_score':'成熟度', 'height_m':'高度', 'scarred':'疤痕'}
OPS = {'gt':'>','ge':'≥','lt':'<','le':'≤','eq':'=','ne':'≠'}
ACTIONS = {'continue':'继续执行', 'reobserve_retry':'回位、重新观测后重试', 'stop':'停止本次采摘'}
RIPENESS = {0:'青果', 1:'半熟果', 2:'熟果'}
CAUSES = {'uncertain':'原因不确定','target_misalignment':'目标未对准','empty_grasp':'抓空',
          'slip':'夹持滑脱','no_progress':'无明显进展','occlusion':'目标遮挡'}


def compact(value, depth=0):
    """Bound UI payloads and exclude camera encodings from decision evidence."""
    if depth > 7:
        return '…'
    if isinstance(value, dict):
        return {str(k):compact(v, depth+1) for k,v in list(value.items())[:60]
                if not any(x in str(k) for x in ('b64','image','crop','path','raw'))}
    if isinstance(value, (tuple,list)):
        return [compact(v, depth+1) for v in value[:60]]
    if isinstance(value, str):
        return '[图像证据]' if value.startswith('data:image/') else value[:1500]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def describe_spec(spec):
    groups = []
    for i, group in enumerate(spec.get('groups', [])):
        count = '全部' if group['count'] == 'all' else str(group['count']) + ' 颗'
        if group.get('mode') == 'at_most':
            count = '最多 ' + count
        terms = ['第 ' + str(i+1) + ' 组：' + count]
        if group.get('ids'):
            terms.append('指定 ' + '、'.join(group['ids']))
        for term in group.get('where', []):
            value = RIPENESS.get(term['value'],term['value']) if term['field']=='ripeness_score' else term['value']
            terms.append(FIELDS.get(term['field'],term['field']) + ' ' + OPS.get(term['op'],term['op']) + ' ' + str(value))
        for rank in group.get('rank', []):
            terms.append('按' + FIELDS.get(rank['field'],rank['field']) + ('从大到小' if rank['direction']=='desc' else '从小到大'))
        if group.get('relax_where'):
            terms.append('允许按备用条件补足（见规约）')
        groups.append(' · '.join(terms))
    if spec.get('exclude_ids'):
        groups.append('保留：' + '、'.join(spec['exclude_ids']))
    return '\n'.join(groups)


class DecisionTrace:
    def __init__(self):
        self.nodes = {}
        self.entries = []
        self.seen = set()
        self.target = None
        self.spec = None
        self.sequence = 0
        self.plan = None

    def result_summary(self, report):
        if not report:
            return None
        if report.get('success'):
            return dict(title='任务达成', detail='已根据入篮回执与复查结果完成结算。')
        if report.get('state')=='rejected':
            return dict(title='指令未通过校验',detail='查看指令校验事件后修改指令。')
        if (report.get('attempts')==0 and self.plan and self.plan['groups']
                and not any(group['candidates'] for group in self.plan['groups'])
                and any(group['deficit']>0 for group in self.plan['groups'])):
            counts = {level:sum(n.get('ripeness_score')==level for n in self.nodes.values()) for level in RIPENESS}
            inventory = '、'.join(f'{RIPENESS[level]} {count} 颗' for level,count in counts.items())
            return dict(title='未执行：没有符合指令的目标',
                        detail=f'当前相机观测到{inventory}。未派发抓取；请调整条件或选择其他场景。')
        if report.get('state')=='blocked':
            return dict(title='采摘中止：执行条件未满足',detail='本次没有完成交付；查看停止事件及诊断证据。')
        return dict(title='任务未完全达成',detail='部分要求未满足，详见结算与执行记录。')

    def record(self, kind, values):
        if kind == 'EXECUTOR_EVENT':
            values = values['event']
            kind = values['type']
        event_id = values.get('event_id')
        if event_id:
            if event_id in self.seen:
                return None
            self.seen.add(event_id)
        if kind == 'MEMORY_INITIALIZED':
            self.nodes = {id:{k:v for k,v in node.items() if k in NODE_FIELDS}
                          for id,node in values['nodes'].items()}
        elif kind == 'MEMORY_PATCH':
            self.nodes.get(values['id'], {}).update({k:v for k,v in values['values'].items() if k in NODE_FIELDS})
            return None
        if kind not in LABELS:
            return None
        stage, title = LABELS[kind]
        target = values.get('target', self.target)
        detail = ''
        if kind == 'MEMORY_INITIALIZED':
            detail = f'从相机观测建立 {len(self.nodes)} 个果实记录。'
        elif kind in ('COMPILING','INSTRUCTION_UPDATE'):
            detail = values.get('instruction','')
        elif kind == 'SPEC_ACCEPTED':
            self.spec = values['spec']
            detail = describe_spec(self.spec)
        elif kind == 'GOAL_PLANNED':
            self.plan = values
            detail = '\n'.join(f'第 {g["group"]+1} 组：匹配 {len(g["candidates"])} 颗'
                + (' · ' + '、'.join(g['candidates']) if g['candidates'] else ' · 无可派发目标')
                + (f' · 缺少 {g["deficit"]} 颗' if g['deficit'] else '') for g in values['groups'])
        elif kind == 'PICK_DISPATCHED':
            self.target = target
            node = self.nodes.get(target, {})
            detail = f'选择 {target} · 第 {values["group"]+1} 组 · 第 {node.get("attempts",1)} 次尝试'
            diameter, ripeness = node.get('diameter_mm'), node.get('ripeness_score')
            if diameter is not None:
                detail += f'\n观测直径 {diameter:.1f} mm'
            if ripeness is not None:
                detail += ' · ' + RIPENESS.get(ripeness,str(ripeness))
        elif kind == 'RECOVERY_DIAGNOSIS':
            diagnosis = values.get('diagnosis', {})
            answer = diagnosis.get('answer', {})
            detail = 'VLM 建议：' + ACTIONS.get(answer.get('action'),str(answer.get('action','未知')))
            detail += '\n简短诊断：' + answer.get('note','无可用诊断')
            detail += '\n约束后建议：' + ACTIONS.get(diagnosis.get('effective_action'),str(diagnosis.get('effective_action','未知')))
            if answer.get('error'):
                title = 'VLM 诊断未通过校验'
                detail = '该诊断未被采纳。\n保守处理：' + ACTIONS.get(diagnosis.get('effective_action'),'停止本次采摘')
                detail += '\n校验原因：' + answer['error']
        elif kind == 'PROGRESS_STALLED':
            detail = '实际决定：' + ACTIONS.get(values.get('action'),str(values.get('action','')))
        elif kind == 'RELEASE':
            detail = ('已检测到释放，正在等待果篮称重稳定。' if values.get('awaiting_basket_load')
                      else '已检测到释放动作；最终交付以回执与复查为准。')
        elif kind == 'BASKET_LOAD_CONFIRMED':
            detail = f'释放后连续 {values["stable_frames"]} 帧检测到新增载荷，最低 {values["load_increase_n"]:.2f} N。'
        elif kind == 'VERDICT':
            verdict = values['verdict']
            detail = {'delivered':'已确认入篮','miss':'抓空','wrong_fruit':'摘错果实','unverified':'证据不足，保留待核验',
                      'dropped_or_lost':'离开果位，交付未确认','timeout':'执行超时'}.get(verdict['status'],verdict['status'])
        elif kind == 'COMPILATION_REJECTED':
            detail = values.get('error','')[:400]
        elif kind == 'TARGET_REOBSERVED':
            detail = '目标重新定位成功' if values.get('result',{}).get('ok') else '未能可靠确认目标，停止派发'
        elif kind == 'VLM_DIAGNOSIS_STARTED':
            detail = f'检查 {values.get("image_count",0)} 张图像及执行状态，等待结构化诊断。'
        elif kind == 'SETTLEMENT':
            report = values.get('report',values)
            summary = self.result_summary(report)
            detail = summary['title'] + '\n' + summary['detail']
        self.sequence += 1
        entry = dict(seq=self.sequence, time=datetime.now().strftime('%H:%M:%S'), type=kind, stage=stage,
                     title=title, target=target, detail=detail, evidence=compact(values))
        self.entries.append(entry)
        self.entries = self.entries[-120:]
        return entry

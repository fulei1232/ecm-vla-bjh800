"""Summarize the registered scale experiment without launching further trials."""
from pathlib import Path
from collections import Counter
import json

RUN=Path(__file__).resolve().parent;ROOT=RUN.parent.parent;STEM='harvestmem_v3_M2_scale_20261118'
def read(path):return json.loads(path.read_text())
state=read(RUN/'pipeline_status.json');assert state['phase']=='complete',state
spec=read(RUN/'protocol.json');training=read(RUN/'results/scale_6000_training.json');bank=read(RUN/'samples/audit.json');calibration=read(RUN/'memory/calibration.json')
evaluations={name:read(RUN/'evals'/name/'summary.json') for name in ('baseline_fresh','scale_regression','scale_fresh') if (RUN/'evals'/name/'summary.json').exists()}
full=read(RUN/'evals/full_task/summary.json');episodes=full['episodes']
def compact_pair(p):
    keys=('event_id','N','noise_seed','physical_k','first_signal','end','strict_success','behavior_success','max_finish_streak','steps','planner_calls','off_policy_steps_checked','native_info','failure_detail')
    return dict(pair_id=p['pair_id'],strict_success=p['strict_success'],**{kind:{k:p[kind].get(k) for k in keys} for kind in ('continue_result','stop_result')})
for e in evaluations.values():e['pairs']=[compact_pair(p) for p in e['pairs']]
perN=[]
for name,e in evaluations.items():
    for n in sorted({p['stop_result']['N'] for p in e['pairs']}):
        selected=[p for p in e['pairs'] if p['stop_result']['N']==n];picks=[p['continue_result'] for p in selected if p['continue_result']['physical_k']==n-1]
        perN.append(dict(evaluation=name,N=n,pairs=len(selected),strict=sum(p['strict_success'] for p in selected),stop=sum(p['stop_result']['strict_success'] for p in selected),
            first_continue=sum(p['continue_result']['first_signal']=='continue' for p in selected),first_stop=sum(p['stop_result']['first_signal']=='stop' for p in selected),
            next_pick=sum(p['strict_success'] for p in picks),next_pick_total=len(picks)))
freshrows=read(RUN/'fresh/rows.json');freshmap={r['id']:r for r in freshrows['rows']}
def key(p):return (p['stop_result']['event_id'],p['stop_result']['noise_seed'])
old={key(p):p for p in evaluations.get('baseline_fresh',{}).get('pairs',[])};new={key(p):p for p in evaluations.get('scale_fresh',{}).get('pairs',[])}
matched=sorted(set(old)&set(new));comparison=dict(pairs=len(matched),initial_success=sum(old[k]['strict_success'] for k in matched),scale_success=sum(new[k]['strict_success'] for k in matched),
    scale_only=[list(k) for k in matched if new[k]['strict_success'] and not old[k]['strict_success']],initial_only=[list(k) for k in matched if old[k]['strict_success'] and not new[k]['strict_success']])
full_by_source=[];full_by_N=[]
def episode_metrics(selected):
    receipts=[r for p in selected for r in p['memory_audit']];decisions=[r for p in selected for r in p['first_decisions']]
    continuations=[r for r in decisions if r['true_count']<r['N']];stops=[r for r in decisions if r['true_count']>=r['N']]
    active_queries=[r for p in selected for r in p['queries'] if r['decision_active']]
    return dict(episodes=len(selected),success=sum(p['success'] for p in selected),outcomes=dict(Counter(p['end'] for p in selected)),
        observed_releases=len(receipts),exact_count_at_release=sum(r['count_error']==0 for r in receipts),
        false_writes=sum(r['accepted'] and r['true_increment']<=0 for r in receipts),missed_writes=sum(not r['accepted'] and r['true_increment']>0 for r in receipts),
        active_queries=len(active_queries),exact_count_at_active_query=sum(r['count_k']==r['true_count'] for r in active_queries),
        first_continue_correct=sum(r['signal']=='continue' for r in continuations),first_continue_total=len(continuations),
        first_stop_correct=sum(r['signal']=='stop' for r in stops),first_stop_total=len(stops))
for source in ('oracle','memory'):
    selected=[p for p in episodes if p['count_source']==source];full_by_source.append(dict(source=source,**episode_metrics(selected)))
    for n in range(2,11):full_by_N.append(dict(source=source,N=n,**episode_metrics([p for p in selected if p['N']==n])))
fullmatch=[]
for seed in (7,37):
    for n in range(2,11):
        pair={p['count_source']:p for p in episodes if p['N']==n and p['noise_seed']==seed}
        assert set(pair)=={'oracle','memory'} and pair['oracle']['layout_seed']==pair['memory']['layout_seed']
        fullmatch.append(dict(N=n,seed=seed,layout_seed=pair['oracle']['layout_seed'],oracle_success=pair['oracle']['success'],memory_success=pair['memory']['success']))
metrics=dict(protocol=spec,status=state,teacher_summary=read(RUN/'teacher_summary.json'),recovery_summary=read(RUN/'recovery_summary.json'),
    bank_count=bank['count'],bank_sha256=bank['sha256'],samples_by_kind=dict(Counter(r['kind'] for r in bank['records'])),samples_by_N=dict(Counter(r['N'] for r in bank['records'])),
    training={k:v for k,v in training.items() if k not in ('records','exposures','projection_updates')},calibration={k:v for k,v in calibration.items() if k!='rows'},
    evaluations=evaluations,per_N=perN,matched_initial_comparison=comparison,fresh_selection=read(RUN/'fresh/selection.json'),fresh_coverage=freshrows['coverage'],
    full=full,full_by_source=full_by_source,full_by_N=full_by_N,matched_full=fullmatch)
names={'baseline_fresh':'原N10起点','scale_regression':'规模训练／旧锚点回归','scale_fresh':'规模训练／全新布局','oracle':'真值计数','memory':'自主计数'}
lines=['HarvestMem v3：混合N规模训练、独立留出与自主计数记忆', '',
    f"规模训练已完成：{training['updates']}次更新，{spec['train_layouts']}个训练布局，N=2–10；最终固定检查点，不根据留出结果挑选中间版本。",
    f"独立留出匹配子集：原起点{comparison['initial_success']}/{comparison['pairs']}，规模训练{comparison['scale_success']}/{comparison['pairs']}。",
    f"留出覆盖：预登记{len(spec['fresh'])}个新布局，{sum(c['complete'] for c in freshrows['coverage'])}个获得成对边界锚点；锚点评估以可提取的固定前缀为条件，专家未达边界的布局不替换。完整任务仍使用每个N预登记的首个布局。",
    '不追求总体100%：所有单例仍按原生40步停止及实际入篮标准判定；没有因失败追加训练或替换布局。','',
    '成对闭环 | 噪声种子 | 严格成对 | 首窗翻转 | 严格停止 | 实际下一颗入篮']
for name,e in evaluations.items():
    for s in e['per_seed']:lines.append(f"{names[name]} | {s['seed']} | {s['strict_pairs']}/{s['pairs']} | {s['boundary']}/{s['pairs']} | {s['stop']}/{s['pairs']} | {s['next_pick']}/{s['next_pick_total']}")
lines += ['', '成对结果按N：', '集合 | N | 严格成对 | 停止 | 实际入篮']
for s in perN:lines.append(f"{names[s['evaluation']]} | {s['N']} | {s['strict']}/{s['pairs']} | {s['stop']}/{s['pairs']} | {s['next_pick']}/{s['next_pick_total']}")
lines += ['', '完整原生任务：每种计数来源9个新布局×2个种子，各18回合；从reset开始，同一最终模型、规划器和原生规则。',
    '计数来源 | 完整任务成功 | 决策查询时计数正确 | 真实继续侧首窗正确 | 真实停止侧首窗正确 | 结局分布']
for s in full_by_source:
    lines.append(f"{names[s['source']]} | {s['success']}/{s['episodes']} | {s['exact_count_at_active_query']}/{s['active_queries']} | {s['first_continue_correct']}/{s['first_continue_total']} | {s['first_stop_correct']}/{s['first_stop_total']} | {s['outcomes']}")
lines += ['完整任务成功采用原生结果，首窗语义另列，不混同严格成对成功率。首窗分类只统计每次实际释放后的第一个决策窗；中间k的继续侧表现来自这些完整任务，无额外同侧扰动试验。未到达某阶段的回合不虚构该阶段样本，完整任务失败仍计入分母。', '',
    '完整任务按N：计数来源 | N | 成功']
for s in full_by_N:lines.append(f"{names[s['source']]} | {s['N']} | {s['success']}/{s['episodes']}")
lines += ['', '自主计数的写入质量（真值仅作事后审计，从不修正记忆）：', '运行来源 | 观察到释放 | 释放时记忆计数准确 | 误写入 | 漏写入']
for s in full_by_source:lines.append(f"{names[s['source']]} | {s['observed_releases']} | {s['exact_count_at_release']}/{s['observed_releases']} | {s['false_writes']} | {s['missed_writes']}")
lines += ['', '全部成对失败：集合 | 锚点/N/噪声 | 继续首窗/结局 | 停止首窗/最长保持/结局']
for name,e in evaluations.items():
    for p in e['pairs']:
        if p['strict_success']:continue
        a,b=p['continue_result'],p['stop_result'];lines.append(f"{name} | {b['event_id']}/N{b['N']}/{b['noise_seed']} | {a['first_signal']}/{a['end']} | {b['first_signal']}/{b['max_finish_streak']}/40/{b['end']}")
lines += ['', '完整任务失败：计数来源 | N/布局/噪声 | 结局 | 原生篮内数 | 记忆数 | 最长保持']
for p in episodes:
    if not p['success']:lines.append(f"{names[p['count_source']]} | {p['N']}/{p['layout_seed']}/{p['noise_seed']} | {p['end']} | {p['native_info'].get('n_in_basket')} | {p['final_memory_count']} | {p['max_finish_streak']}/40")
lines += ['', '数据、预算与范围：',
    f"训练布局80、专家前缀160、边界锚点320；专家样本统计：{metrics['teacher_summary']}。",
    f"实际偏离状态：{metrics['recovery_summary']}。",
    f"训练样本库{bank['count']}窗口，按来源：{metrics['samples_by_kind']}；按N：{metrics['samples_by_N']}。",
    f"实际曝光按来源：{training['exposure_by_kind']}；按N：{training['exposure_by_N']}。",
    '每批8继续/8停止，每类各1个旧样本槽位，共12.5%回放；新数据按N、布局、查询均衡。没有907专门配额，没有沿用上轮失败的慢J1标签替换。',
    '继续侧k采样0..N-1，停止侧k采样N..10；N仍只来自原任务指令，模型没有接收N-k或完成标志。L2参数范围不变，未升L3。',
    'J5权重8从N10停止推广到所有停止标签，其余动作维、20步预测/16步执行、历史、归一化及原生判定不变。',
    '物理计数为N-1的继续分支要求实际下一颗入篮并满足原2步receipt；物理已N的反事实继续仅验首16步语义，不能当作实际采摘成功。',
    '停止标准保持七关节各距休息位≤0.05rad、速度≤0.05rad/s、双指开度≥0.03m、绿灯且未抓物，连续40步；不插入专家停止动作或额外等待。',
    f"初始检查点 {spec['initial_checkpoint']}",f"初始SHA256 {spec['initial_sha256']}",f"最终检查点 {RUN/'checkpoints/scale_6000.npz'}",f"最终SHA256 {training['checkpoint_sha256']}",
    f"门控关闭逐值核验{training['gate_off_command_rows']}行，闭环继续核对实际命令；源检查点未改：{state['initial_unchanged']}。", '',
    '独立留出：从6200000起，按生成顺序选每个N的前2个新几何，共18布局；排除原200前缀涉及的布局和上一轮3个新布局。布局固定在任何模型结果产生前；无结果驱动替换。',
    '布局选择：'+str([(r['N'],r['seed']) for r in spec['fresh']]),'锚点覆盖：'+str(freshrows['coverage']),
    '旧20布局划分不作为本轮独立泛化结论，因为基座曾见过；1239/232/1197未参与新增训练或本轮评估。', '',
    '自主记忆实现：使用已经执行的夹爪命令、两指实测位置、TCP和固定篮区标定；最近5个闭合命令观测中，双指间隙扣除命令对应的空夹爪间隙，取中位数作为持物证据，释放触发后仅写入一次。回合从0计数，空抓不直接加1；不接收N、篮内真值、果实状态或oracle阶段。',
    f"训练校准：正例{calibration['positives']}，负例{calibration['negatives']}；间隙阈值{calibration['threshold']:.8f}m；训练真阳性率{calibration['train_true_positive_rate']:.4f}，假阳性率{calibration['train_false_positive_rate']:.4f}。这是训练校准结果，不是留出成功率。",
    '该模块是本体状态驱动的事件计数记忆，不是视觉篮内计数；持物释放后掉落/反弹等情况可能误计，实际影响由上面的完整任务结果衡量。',
    '当前仍使用共享几何候选和既有采摘规划器，未证明完全自主视觉目标定位；只完成一个训练随机种子、一次固定6000更新和已登记评估，没有额外超参数搜索。',
    '远端目录 '+str(RUN)]
reports=ROOT/'reports';reports.mkdir(exist_ok=True)
(reports/(STEM+'_metrics.json')).write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
(reports/(STEM+'_report.txt')).write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:24]))

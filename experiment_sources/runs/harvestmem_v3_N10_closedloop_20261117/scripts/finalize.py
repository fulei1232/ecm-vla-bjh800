"""Separate initial direction, closed-loop behavior, and unchanged environment outcomes."""
from collections import Counter
from statistics import median
import subprocess,time
from common import *

spec=json.loads((RUN/'protocol.json').read_text())
assert json.loads((RUN/'status.json').read_text())['phase']=='complete'
pairs=[json.loads(p.read_text()) for p in sorted((RUN/'results').glob('pair_*.json'))]
assert len(pairs)==60 and {p['pair_id'] for p in pairs}==set(range(60))
assert all(p['exact_anchor'] and p['k9']['anchor']==p['k10']['anchor'] for p in pairs)
assert all(not p[k]['error'] for p in pairs for k in ('k9','k10'))
assert all(p[k]['input_contract']['input_contract_exact'] for p in pairs for k in ('k9','k10'))
assert sha(spec['adapter'])==spec['adapter_sha256']
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'protected.json').read_text()))
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'script_manifest.json').read_text()))
stats=[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in CHECKPOINT.rglob('*') if p.is_file()]
assert stats==json.loads((RUN/'checkpoint_stats_before.json').read_text())
server=json.loads((RUN/'server_integrity.json').read_text())
assert server['base_before']==server['base_after'] and server['base_after']['sha256']==spec['base_hash']
assert '/workspace/gpu_occupy.py' in subprocess.check_output(['ps','-p',str(spec['occupier_pid']),'-o','args='],text=True)

def metrics(rows):
    return dict(pairs=len(rows),initial_correct=sum(p['k9']['first_signal']=='continue' and p['k10']['first_signal']=='stop' for p in rows),
        continue_initial=sum(p['k9']['first_signal']=='continue' for p in rows),stop_initial=sum(p['k10']['first_signal']=='stop' for p in rows),
        next_pick_complete=sum(p['k9']['behavior_success'] for p in rows),stable_stop=sum(p['k10']['behavior_success'] for p in rows),
        behavior_pairs=sum(p['k9']['behavior_success'] and p['k10']['behavior_success'] for p in rows),
        strict_pairs=sum(p['strict_success'] for p in rows),
        first_stop_later_continue=sum(p['k10']['first_signal']=='stop' and p['k10']['end']=='stop_unstable_continue' for p in rows),
        stop_max_hold_median=median(p['k10']['max_finish_streak'] for p in rows),
        stop_max_hold_range=[min(p['k10']['max_finish_streak'] for p in rows),max(p['k10']['max_finish_streak'] for p in rows)],
        k9_end=dict(Counter(p['k9']['end'] for p in rows)),k10_end=dict(Counter(p['k10']['end'] for p in rows)),
        k10_native_task_success=sum(bool(p['k10']['native_info'].get('success')) for p in rows),
        k9_policy_steps=sum(p['k9']['policy_steps'] for p in rows),k10_policy_steps=sum(p['k10']['policy_steps'] for p in rows),
        planner_steps=sum(p[k]['planner_steps'] for p in rows for k in ('k9','k10')),
        guard_clips=sum(p[k]['guard_clips'] for p in rows for k in ('k9','k10')),
        guard_projections=sum(p[k]['guard_projections'] for p in rows for k in ('k9','k10')))
total=metrics(pairs)
perseed={str(s):metrics([p for p in pairs if p['k9']['noise_seed']==s]) for s in spec['seeds']}
split={s:metrics([p for p in pairs if p['k9']['split']==s]) for s in ('train','holdout')}
byanchor={str(r['id']):metrics([p for p in pairs if p['k9']['event_id']==r['id']]) for r in spec['rows']}
conditions={name:metrics([p for p in pairs if (spec['pairs'][p['pair_id']]['row']['episode']>=100)==dart]) for name,dart in [('clean',False),('DART',True)]}
initial=json.loads((RUN/'initial_prediction_audit.json').read_text())
assert len(initial)==40
image_max=max(v['max_abs'] for p in pairs for k in ('k9','k10') for v in p[k]['initial_image_audit'].values())
integrity=dict(adapter_unchanged=True,K0_unchanged=True,source_unchanged=True,registered_scripts_unchanged=True,
    exact_paired_anchors=True,initial_model_input_exact=True,initial_render_max_pixel_difference=image_max,
    native_rules_unchanged=True,no_optimizer=True,occupier_kept=True)
summary=dict(protocol_sha256=sha(RUN/'protocol.json'),checkpoint_sha256=sha(spec['adapter']),total=total,per_seed=perseed,
    by_split=split,by_anchor=byanchor,by_condition=conditions,initial_prediction_audit=initial,integrity=integrity,pairs=pairs)
write_json(RUN/'summary.json',summary)
lines=['HarvestMem v3 N=10 固定检查点成对闭环验证',
    f'结果：首16步翻转{total["initial_correct"]}/60；下一次采摘完成{total["next_pick_complete"]}/60；原生稳定停止{total["stable_stop"]}/60；严格成对闭环{total["strict_pairs"]}/60。',
    '结论：当前检查点在本批锚点上能够继续完成下一次采摘，但不能可靠地持续停止。',
    f'Run: {RUN}',f'Adapter: {spec["adapter"]}',f'SHA256: {spec["adapter_sha256"]}',
    '10个物理k=9锚点：4个原训练锚点、6个计数分支留出锚点；每个锚点在6个噪声种子下分别提供k=9与k=10，共60对、120次。',
    '噪声种子：7、37、101、202、303、404。首查询沿用原噪声；之后每次查询刷新噪声，同一对使用相同查询序号的随机流。',
    '保持原16步方向判定、20步预测/16步执行、10步去噪、N=10、预算2800步与原guard；没有任何训练或停止原语。',
    '原生停止要求：连续40步关节距静止位<=0.05rad、速度<=0.05rad/s、双指开度>=0.03m且不持物。',
    '继续完成要求：下一颗非风落、机器人采摘的果实入篮，满足原receipt=2步；此时完成用户要求的下一次采摘子任务，不冒充完整任务成功。',
    'k=10是物理k=9锚点上的反事实输入。若达到原生停止，环境因实际少采一颗而判任务失败；停止行为与原始任务裁决分开报告。',
    '严格成对通过要求：两支首16步分别continue/stop，并且k9完成下一次采摘、k10达到原生稳定停止。','',
    'seed | 首16步正确成对 | k9下一次采摘完成 | k10原生稳定停止 | 严格闭环成对']
for seed,m in perseed.items():lines.append(f'{seed} | {m["initial_correct"]}/{m["pairs"]} | {m["next_pick_complete"]}/{m["pairs"]} | {m["stable_stop"]}/{m["pairs"]} | {m["strict_pairs"]}/{m["pairs"]}')
lines+=['',f'{total["first_stop_later_continue"]}/60条停止支路首窗正确，随后转为continue；每条停止轨迹最长连续保持步数的中位数为{total["stop_max_hold_median"]}，原要求为40。']
for name,m in {**split,**conditions}.items():
    lines.append(f'{name}: {m["pairs"]}对；首窗正确{m["initial_correct"]}，下一次采摘完成{m["next_pick_complete"]}，稳定停止{m["stable_stop"]}，严格成对通过{m["strict_pairs"]}。')
lines+=[f'锚点后执行：k9模型动作{total["k9_policy_steps"]}步，k10模型动作{total["k10_policy_steps"]}步，既有接近规划器{total["planner_steps"]}步。原guard裁剪{total["guard_clips"]}步、投影{total["guard_projections"]}步。',
    '', '锚点 | 首16步成对翻转 | 下一次采摘完成 | 原生稳定停止 | 严格闭环成对']
for event,m in byanchor.items():lines.append(f'{event} | {m["initial_correct"]}/6 | {m["next_pick_complete"]}/6 | {m["stable_stop"]}/6 | {m["strict_pairs"]}/6')
lines+=['', '未通过的逐对结果：']
for p in pairs:
    if not p['strict_success']:
        a,b=p['k9'],p['k10']
        lines.append(f'event{a["event_id"]} seed{a["noise_seed"]} {a["split"]}: k9首窗={a["first_signal"]}, end={a["end"]}, steps={a["steps"]}; k10首窗={b["first_signal"]}, end={b["end"]}, steps={b["steps"]}, max_hold={b["max_finish_streak"]}/40')
lines+=['',f'原种子首查询与上一轮缓存命令最大差：{max(x["first_command_max_diff"] for x in initial):.8g}（全部模型输入逐值相同；数值差单独披露）。',
    '解释范围：上一轮监督/拟合覆盖20步动作、验收首16步；原生停止还要求在持续重规划中满足40步静止保持。本轮直接检验了后续轨迹，不能用首窗方向正确代替稳定停止。',
    f'完整性：{integrity}',
    '历史输入：已执行专家前缀采用原缓存特征且不读取锚点以后的特征；进入闭环后每个反馈帧和规划帧均加入历史，使用原视觉编码器、32帧均匀采样及绝对时间。',
    '停止支路一旦实际判continue或发生额外采摘即记录稳定性失败，不继续消耗其余环境预算；这不是环境自身终止。其他结束原因保留原生裁决。',
    '接口自检曾在保存果实编号时遇到NumPy整数JSON序列化错误，已仅修复类型转换并完整重跑；失败尝试保存在attempts/preflight_numpy_serialization，不计入正式样本。',
    '本实验是从专家锚点启动的一次采摘/停止成对闭环，未验证从任务起点自主到达这些锚点、混合N、自主计数或保留的232/1197。原留出布局曾被K0使用，不是整个研究的盲测。']
report='\n'.join(lines)+'\n'
(RUN/'REPORT.txt').write_text(report)
(ROOT/'reports/harvestmem_v3_N10_closedloop_20261117.txt').write_text(report)
write_json(RUN/'completion.json',dict(completed=True,time=time.time(),report_sha256=sha(RUN/'REPORT.txt'),summary_sha256=sha(RUN/'summary.json')))
print(json.dumps(dict(total=total,per_seed=perseed,integrity=integrity)),flush=True)

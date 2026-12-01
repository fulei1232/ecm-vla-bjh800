"""Summarize matched causal diagnostics without replacing the original benchmark."""
from collections import Counter
from statistics import median
import subprocess,time
import numpy as np
from common import *

spec=json.loads((RUN/'protocol.json').read_text())
assert json.loads((RUN/'status.json').read_text())['phase']=='complete'
pairs=[json.loads(p.read_text()) for p in sorted((RUN/'results').glob('pair_*.json'))]
assert len(pairs)==12 and all(p['exact_anchor'] and p['first16_model_prefix_exact'] for p in pairs)
assert all(not x['error'] for p in pairs for x in p['modes'].values())
assert all(q['decision_active'] for p in pairs for mode in ('refresh','fixed_noise') for q in p['modes'][mode]['queries'])
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'protected.json').read_text()))
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'script_manifest.json').read_text()))
assert sha(RUN/'cached_analysis.json')==spec['cached_analysis_sha256']
assert sha(spec['adapter'])==spec['adapter_sha256']
stats=[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in CHECKPOINT.rglob('*') if p.is_file()]
assert stats==json.loads((RUN/'checkpoint_stats_before.json').read_text())
server=json.loads((RUN/'server_integrity.json').read_text())
assert server['base_before']==server['base_after'] and server['adapter_before']==server['adapter_after']
assert '/workspace/gpu_occupy.py' in subprocess.check_output(['ps','-p','1501965','-o','args='],text=True)
rest=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])

def trace(pair_id,mode):
    return [json.loads(l) for l in (RUN/'cases'/f'pair_{pair_id:03d}_{mode}'/'steps.jsonl').read_text().splitlines()]

by_mode={}
for mode in spec['modes']:
    cases=[p['modes'][mode] for p in pairs]
    by_mode[mode]=dict(cases=len(cases),native_stable=sum(x['behavior_success'] for x in cases),
        first_stop=sum(x['first_signal']=='stop' for x in cases),strict_success=sum(x['strict_success'] for x in cases),
        end=dict(Counter(x['end'] for x in cases)),hold_max_median=median(x['max_finish_streak'] for x in cases),
        steps=sum(x['steps'] for x in cases),model_steps=sum(x['policy_steps'] for x in cases),diagnostic_steps=sum(x['diagnostic_steps'] for x in cases))
contrasts={mode:dict(rescued=sum(not p['modes']['refresh']['behavior_success'] and p['modes'][mode]['behavior_success'] for p in pairs),
    lost=sum(p['modes']['refresh']['behavior_success'] and not p['modes'][mode]['behavior_success'] for p in pairs)) for mode in spec['modes'][1:]}

old=json.loads((CLOSED/'summary.json').read_text())
old_index={(p['k10']['event_id'],p['k10']['noise_seed']):p['k10'] for p in old['pairs']}
reproduction=[];target_audit=[]
for p in pairs:
    current=p['modes']['refresh'];previous=old_index[current['event_id'],current['noise_seed']]
    a=trace(p['pair_id'],'refresh')
    b=[json.loads(l) for l in (CLOSED/'cases'/f"pair_{previous['pair_id']:03d}_k10"/'steps.jsonl').read_text().splitlines()]
    reproduction.append(dict(event_id=current['event_id'],seed=current['noise_seed'],old_stable=previous['behavior_success'],new_stable=current['behavior_success'],
        first16_joint_command_max_diff=float(abs(np.asarray([x['command'][:7] for x in a[:16]])-np.asarray([x['command'][:7] for x in b[:16]])).max()),
        old_end=previous['end'],new_end=current['end'],old_steps=previous['steps'],new_steps=current['steps']))
    held=trace(p['pair_id'],'terminal_hold')
    target=np.asarray(held[15]['executed'])
    assert all(np.array_equal(np.asarray(x['command']),target) for x in held[16:])
    target_audit.append(dict(event_id=current['event_id'],seed=current['noise_seed'],target_error=(target[:7]-rest).tolist(),
        target_max_error=float(abs(target[:7]-rest).max()),native_stable=p['modes']['terminal_hold']['behavior_success'],end=p['modes']['terminal_hold']['end']))

probe_rows=[]
for path in sorted((RUN/'probes').glob('*.json')):
    x=json.loads(path.read_text());state=np.asarray(x['current_state'][:7]);goal=rest-state
    for mode in ('refresh','fixed_noise'):
        targets=np.asarray(x['predictions'][mode])[:,15,:7];delta=targets-state;mean=targets.mean(0)
        spread=float(np.sqrt(((targets-mean)**2).sum(1).mean()))
        probe_rows.append(dict(pair_id=x['pair_id'],event_id=x['event_id'],seed=x['trajectory_seed'],query=x['query'],mode=mode,
            start_error_l2=float(np.linalg.norm(goal)),mean_target_error_l2=float(np.linalg.norm(mean-rest)),
            mean_target_farther=bool(np.linalg.norm(mean-rest)>np.linalg.norm(goal)),
            mean_delta_outward=bool(np.dot(mean-state,goal)<0),
            individual_outward=int((delta@goal<0).sum()),individual_target_farther=int((np.linalg.norm(targets-rest,axis=1)>np.linalg.norm(goal)).sum()),
            target_std_rad=targets.std(0).tolist(),mean_delta_rad=(mean-state).tolist(),
            noise_spread_l2=spread,mean_error_over_noise_spread=float(np.linalg.norm(mean-rest)/max(spread,1e-12)),
            executed_vs_probe_max_diff=x['executed_vs_probe_max_diff']))
post=[r for r in probe_rows if r['query']>0 and r['mode']=='refresh']
probe_summary=dict(observation_states=len(probe_rows)//2,post_initial_states=len(post),
    mean_target_farther=sum(x['mean_target_farther'] for x in post),mean_delta_outward=sum(x['mean_delta_outward'] for x in post),
    all_six_target_farther=sum(x['individual_target_farther']==6 for x in post),all_six_outward=sum(x['individual_outward']==6 for x in post),
    mean_error_exceeds_noise_spread=sum(x['mean_error_over_noise_spread']>1 for x in post),
    max_executed_vs_probe_difference=max(x['executed_vs_probe_max_diff'] for x in probe_rows))
reproduction_summary=dict(changed_outcomes=sum(x['old_stable']!=x['new_stable'] for x in reproduction),
    lost=sum(x['old_stable'] and not x['new_stable'] for x in reproduction),
    gained=sum(not x['old_stable'] and x['new_stable'] for x in reproduction),
    first16_joint_command_max_diff=max(x['first16_joint_command_max_diff'] for x in reproduction))
cached=json.loads((RUN/'cached_analysis.json').read_text())['summary']
integrity=dict(K0_memory_unchanged=True,adapter_memory_unchanged=True,checkpoint_files_unchanged=True,
    original_sources_and_traces_unchanged=True,registered_scripts_unchanged=True,thresholds_unchanged=True,
    all_four_modes_anchor_exact=True,first16_three_model_arms_exact=True,gate_stays_active=True,no_optimizer=True,occupier_kept=True)
summary=dict(protocol_sha256=sha(RUN/'protocol.json'),diagnostic_only=True,not_acceptance=True,original_acceptance=spec['original_acceptance_unchanged'],
    cached_analysis=cached,by_mode=by_mode,paired_contrasts=contrasts,baseline_reproduction=reproduction,baseline_reproduction_summary=reproduction_summary,terminal_target_audit=target_audit,
    same_state_probe_summary=probe_summary,same_state_probes=probe_rows,integrity=integrity,pairs=pairs)
write_json(RUN/'summary.json',summary)

labels={'refresh':'原流程：每次刷新噪声','fixed_noise':'固定同一噪声，继续反馈重规划','terminal_hold':'固定首16步最后动作目标（诊断控制）','expert_stop':'专家回位并保持（诊断控制）'}
lines=['HarvestMem v3 N=10 停止失败原因诊断',
    '结论：停止后的持续重规划是主要失稳环节，表现为速度脉冲反复打断静止保持，以及动作目标逐渐远离静止位。少数起始停止目标本身也未充分回位。',
    f'匹配对照：原流程{by_mode["refresh"]["native_stable"]}/12；固定噪声{by_mode["fixed_noise"]["native_stable"]}/12；末端目标保持{by_mode["terminal_hold"]["native_stable"]}/12；专家停止{by_mode["expert_stop"]["native_stable"]}/12。',
    '全部门槛与检查点保持不变；本轮对照不替代原来的60对闭环结果（继续60/60，稳定停止2/60）。',
    f'Run: {RUN}',f'Checkpoint: {spec["adapter"]}',f'Checkpoint SHA256: {spec["adapter_sha256"]}',
    '诊断选择：387、397、907、1205四个锚点，噪声7、37、303，共12组四路对照。样本特意包含失败锚点与两条原成功条件，不是新的无偏验收集。',
    '所有组使用同一物理k=9锚点、输入k=10；三条模型起始支路的首16步命令和物理反馈逐项完全一致。',
    '原生停止仍要求连续40步关节误差<=0.05rad、速度<=0.05rad/s、双指开度>=0.03m且不持物；原预算、环境N=10和guard不变。',
    '在实际只采9颗的锚点停住时，环境仍报告少采任务失败；这里单独统计是否达到原生停止动作条件。','',
    '对照 | 达到原生稳定停止 | 最长保持步数的中位数 | 结束原因']
for mode,m in by_mode.items():lines.append(f'{labels[mode]} | {m["native_stable"]}/12 | {m["hold_max_median"]} | {m["end"]}')
lines+=['','全量原60条停止轨迹的证据：',
    f'- 静止计数中断{cached["holding_breaks"]}次；仅速度超限388次，姿态和速度同时超限17次，仅姿态超限8次。',
    f'- {cached["breaks_first4_of_query"]}次中断在新动作块前4步，占{cached["breaks_first4_of_query"]/cached["holding_breaks"]:.1%}；这些位置只占全部执行帧的{cached["frame_fraction_first4"]:.1%}。',
    f'- 首窗口最后动作目标已有{cached["command16_within_pose_tolerance"]}/60处于原关节容差内，但连续重规划后，{cached["later_queries_target_farther"]}/{cached["later_queries"]}次末端动作目标离静止位更远。',
    '- 48条失败轨迹完全没有guard裁剪；10条有裁剪的轨迹都先出现姿态超限、后发生首次裁剪。不能把guard裁剪当作多数失败的起因。',
    '- 原配对验证中继续分支已完成60/60；本轮针对拖低配对成功率的停止分支做匹配诊断，没有重跑继续分支。',
    '',f'匹配对照相对于原流程的救回/变差数量：{contrasts}',
    '',f'同一观测/历史下的六噪声探针：共{probe_summary["observation_states"]}个状态，其中{probe_summary["post_initial_states"]}个为首查询之后。',
    f'- 后续状态中，{probe_summary["mean_target_farther"]}/{probe_summary["post_initial_states"]}的六噪声平均末端目标比当前姿态更远离静止位；{probe_summary["all_six_target_farther"]}个状态的六个预测全部如此。',
    f'- {probe_summary["mean_delta_outward"]}/{probe_summary["post_initial_states"]}个状态的平均动作增量方向背离回位方向；{probe_summary["mean_error_exceeds_noise_spread"]}个状态的平均目标残差大于噪声分散程度。',
    f'- 真正执行的预测与同输入、同噪声探针的最大差异为{probe_summary["max_executed_vs_probe_difference"]}；探针不消耗执行随机流，也不更新模型状态。',
    '探针的额外预测从未执行。这里的均值、方向和分散程度只描述登记的6个噪声，不声称等于整个噪声分布的期望。','',
    '残余失败：末端目标保持唯一失败的是907、种子303。首16步最后目标的第1、5关节误差分别为+0.070563、-0.065459rad，已超过0.05rad；到原预算耗尽（再执行1534步），实际误差仍约+0.070555、-0.065458rad，关节速度已接近零。这是起始目标未充分回位，不能靠等待消除。',
    '907、种子7在本轮中：原流程最长保持15步；固定噪声2步；末端目标保持和专家停止均达到40步。这说明该条件不能仅靠固定采样噪声恢复稳定。','',
    'event seed | 原流程 | 固定噪声 | 末端目标保持 | 专家停止']
for p in pairs:
    x=p['modes']['refresh'];parts=[f"{int(p['modes'][m]['behavior_success'])} ({p['modes'][m]['max_finish_streak']}/40, {p['modes'][m]['end']}, {p['modes'][m]['steps']}步)" for m in spec['modes']]
    lines.append(f'{x["event_id"]} {x["noise_seed"]} | '+' | '.join(parts))
lines+=['','复现和解释边界：',
    f'- 原流程在所选12组中的原稳定数为{sum(x["old_stable"] for x in reproduction)}，本进程重跑为{sum(x["new_stable"] for x in reproduction)}；首16步关节命令的最大跨进程差为{max(x["first16_joint_command_max_diff"] for x in reproduction):.8g}rad。权重未变，本轮因果对照使用同一进程，并核验首16步完全相同。',
    f'- 总数相同但个案有{reproduction_summary["changed_outcomes"]}/12变化（原成功变失败{reproduction_summary["lost"]}，原失败变成功{reproduction_summary["gained"]}），说明跨进程闭环复现也很脆弱；尚未定位数值差的具体后端算子来源。',
    '- 固定噪声只改变采样时序；末端动作保持和专家回位是诊断干预，不是训练结果或可替代的模型验收分数。',
    '- 原训练只监督20步动作并验收首16步，未覆盖本轮连续回位保持轨迹；这提示训练覆盖缺口，但没有进行新的训练消融，不能断言唯一训练原因或模型容量不足。',
    f'- 完整性检查：{integrity}',
    '- 未训练新模型、未更换注入位置；未验证混合N、从任务起点完整运行、自主计数或保留的232/1197。']
report='\n'.join(lines)+'\n';(RUN/'REPORT.txt').write_text(report)
(ROOT/'reports/harvestmem_v3_N10_stop_diagnosis_20261117.txt').write_text(report)
write_json(RUN/'completion.json',dict(completed=True,time=time.time(),report_sha256=sha(RUN/'REPORT.txt'),summary_sha256=sha(RUN/'summary.json')))
print(json.dumps(dict(by_mode=by_mode,contrasts=contrasts,probe=probe_summary,integrity=integrity)),flush=True)

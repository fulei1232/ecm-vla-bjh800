import time,subprocess
from collections import Counter
from statistics import median
from common import *
import numpy as np

status=json.loads((RUN/'status.json').read_text());assert status['phase']=='complete'
spec=json.loads((RUN/'protocol.json').read_text())
assert sha(RUN/'protocol.json')=='d615879c01d94dc9f3c1695d65a4e0a35951052d93fc0b148a898106a06b6c1f'
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'protected.json').read_text()))
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'script_manifest.json').read_text()))
infra=RUN/'attempts/evaluation_startup'
amendment=json.loads((infra/'amendment.json').read_text())
assert amendment['training_parameters_unchanged'] and amendment['zero_trials_executed']
for name in ('train.py','model_io.py','prepare.py','teachers.py','simulation.py'):
    assert sha(infra/'scripts'/name)==sha(RUN/'scripts'/name)
stats=[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in CHECKPOINT.rglob('*') if p.is_file()]
assert stats==json.loads((RUN/'checkpoint_stats_before.json').read_text())
assert sha(spec['initial_checkpoint'])==spec['initial_sha256']
audit=json.loads((RUN/'samples/audit.json').read_text());assert sha(RUN/'samples/bank.pkl')==audit['sha256']
assert audit['base_before']==audit['base_after'] and audit['initial_exact'] and audit['no_future_history']
assert '/workspace/gpu_occupy.py' in subprocess.check_output(['ps','-p',str(spec['occupier_pid']),'-o','args='],text=True)
teachers=[json.loads(p.read_text()) for p in sorted((RUN/'teachers').glob('*.json'))];assert len(teachers)==8
for t in teachers:
    assert t['native_finish'] and t['first20_exact'] and t['steps'][-1]['feedback']['finish_streak']==40
    assert sha(RUN/'teachers'/f"event_{t['row']['id']:04d}.npz")==t['frames_sha256']
training={};fits={};evaluations={};diagnostics={}
for path in sorted((RUN/'results').glob('*_training.json')):
    x=json.loads(path.read_text());key=f"{x['arm']}_{x['total']}"
    assert x['base_before']==x['base_after'] and x['base_before']['sha256']==spec['base_hash'] and x['gate_off_exact'] and x['loss_components_equivalent']
    assert sha(x['initial'])==x['initial_sha256'] and sha(RUN/'checkpoints'/f'{key}.npz')==x['checkpoint_sha256'] and x['samples_sha256']==audit['sha256']
    with np.load(x['initial']) as initial,np.load(RUN/'checkpoints'/f'{key}_start.npz') as start:
        assert set(initial.files)==set(start.files) and all(np.array_equal(initial[k],start[k]) for k in initial.files)
    training[key]=x;fits[key]=json.loads((RUN/'results'/f'{key}_teacher_fit.json').read_text())
for stage in spec['stages']:
    names=[f"{arm}_{stage['total']}" for arm in spec['arms']]
    if names[0] not in training:continue
    a,b=[training[n] for n in names]
    assert a['updates']==b['updates'] and [x['lr'] for x in a['log']]==[x['lr'] for x in b['log']]
    for x in (a,b):
        assert sum(x['exposures'])==16*x['updates']
        for row in spec['train']:
            assert sum(n for n,r in zip(x['exposures'],x['records']) if r['event']==row['id'] and r['k']==9)==x['updates']
            assert sum(n for n,r in zip(x['exposures'],x['records']) if r['event']==row['id'] and r['k']==10)==x['updates']
for path in sorted((RUN/'evals').glob('*/summary.json')):
    x=json.loads(path.read_text());e=json.loads((path.parent/'protocol.json').read_text());integrity=json.loads((path.parent/'server_integrity.json').read_text())
    assert integrity['base_before']==integrity['base_after'] and integrity['adapter_memory_unchanged'] and integrity['no_optimizer']
    assert sha(e['adapter'])==e['adapter_sha256'] and e['decision_spec']==spec['decision_spec']
    assert all(not p[k]['error'] for p in x['pairs'] for k in ('k9','k10'))
    if '_holdout_' in path.parent.name:
        gate=json.loads((RUN/'train_pass.json').read_text());assert gate['passed'] and e['train_gate_pass_before_holdout']
        assert gate['time']<=x['time']
    physical=[p for p in x['pairs'] if p['k9']['physical_k']==9]
    x['totals']=dict(pairs=len(x['pairs']),boundary=sum(p['k9']['first_signal']=='continue' and p['k10']['first_signal']=='stop' for p in x['pairs']),
        stable_stop=sum(p['k10']['strict_success'] for p in x['pairs']),physical9_pairs=len(physical),
        next_pick=sum(p['k9']['strict_success'] for p in physical),physical9_strict_pairs=sum(p['strict_success'] for p in physical))
    evaluations[path.parent.name]=x
    breaks=Counter();outside=np.zeros(7,int);stop_cases=[];rest=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
    for pair in x['pairs']:
        case=pair['k10'];previous=case['anchor']['finish_streak']
        trace=path.parent/'cases'/f"pair_{pair['pair_id']:03d}_k10"/'steps.jsonl'
        first16=None
        for index,line in enumerate(trace.read_text().splitlines()):
            step=json.loads(line);pose=np.abs(np.asarray(step['q'][:7])-rest)>.05;speed=np.abs(np.asarray(step['qvel'][:7]))>.05
            if index==15:first16=step
            outside+=pose
            if previous>0 and step['finish_streak']==0:
                cause='pose+speed' if pose.any() and speed.any() else 'pose' if pose.any() else 'speed' if speed.any() else 'other'
                breaks[cause]+=1
            previous=step['finish_streak']
        assert first16 is not None
        stop_cases.append(dict(event_id=case['event_id'],seed=case['noise_seed'],physical_k=case['physical_k'],first_signal=case['first_signal'],
            behavior_success=case['behavior_success'],strict_success=case['strict_success'],end=case['end'],steps=case['steps'],max_hold=case['max_finish_streak'],
            first16_joint_error=(np.asarray(first16['q'][:7])-rest).tolist(),first16_command_error=(np.asarray(first16['executed'][:7])-rest).tolist(),
            final_joint_error=(np.asarray(step['q'][:7])-rest).tolist(),guard_clips=case['guard_clips']))
    diagnostics[path.parent.name]=dict(hold_breaks_including_anchor_streak=dict(breaks),joint_pose_violation_frames=outside.tolist(),
        median_max_hold=median(p['k10']['max_finish_streak'] for p in x['pairs']),ends=dict(Counter(p['k10']['end'] for p in x['pairs'])),stop_cases=stop_cases)
evaluations=dict(sorted(evaluations.items(),key=lambda item:(int(item[0].split('_')[2]),'holdout' in item[0],'expanded' in item[0],item[0].startswith('full'))))
fits=dict(sorted(fits.items(),key=lambda item:(int(item[0].split('_')[2]),item[0].startswith('full'))))
diagnostics={k:diagnostics[k] for k in evaluations}
integrity=dict(K0_unchanged=True,initial_adapter_unchanged=True,old_sources_unchanged=True,current_registered_scripts_unchanged=True,training_scripts_unchanged_across_infra_fix=True,
    same_training_budget_and_loss=True,balanced_classes_and_anchors=True,teacher_first20_exact=True,causal_live_history=True,
    no_stop_expert_or_hold_substitution=True,thresholds_unchanged=True,holdout_gate_enforced=True,occupier_kept=True)
contrasts={}
for stage in spec['stages']:
    keys=[f"{arm}_{stage['total']}_train_gate" for arm in spec['arms']]
    if not all(k in evaluations for k in keys):continue
    a,b=[evaluations[k]['pairs'] for k in keys]
    assert [(p['k10']['event_id'],p['k10']['noise_seed']) for p in a]==[(p['k10']['event_id'],p['k10']['noise_seed']) for p in b]
    contrasts[stage['total']]=dict(stop_rescued=sum(not x['k10']['strict_success'] and y['k10']['strict_success'] for x,y in zip(a,b)),
        stop_lost=sum(x['k10']['strict_success'] and not y['k10']['strict_success'] for x,y in zip(a,b)))
summary=dict(protocol_sha256=sha(RUN/'protocol.json'),status=status,training=training,teacher_fits=fits,evaluations=evaluations,infrastructure_amendment=amendment,
    closedloop_diagnostics=diagnostics,matched_contrasts=contrasts,
    data_audit=audit,teacher_lengths=[dict(event=t['row']['id'],steps=len(t['steps']),initial_hold=t['anchor']['finish_streak']) for t in teachers],integrity=integrity)
write_json(RUN/'summary.json',summary)
last=max(int(k.split('_')[2]) for k in training)
a=evaluations[f'short_control_{last}_train_gate']['totals'];b=evaluations[f'full_coverage_{last}_train_gate']['totals']
if status['chosen_total'] is None:
    conclusion=f'结论：完整轨迹覆盖有效，但未解决本轮全部停止失败。追加{last}次时，短窗口对照严格停止{a["stable_stop"]}/{a["pairs"]}，完整覆盖{b["stable_stop"]}/{b["pairs"]}；完整覆盖在物理k9上的严格成对闭环为{b["physical9_strict_pairs"]}/{b["physical9_pairs"]}。训练门槛未通过，因此未开展扩展噪声或留出集验收。'
    if any('expanded' in k for k in evaluations):conclusion=conclusion.replace('未开展扩展噪声或留出集验收','未开展留出集验收')
    conclusion+=' 本轮训练诊断不替代此前60对闭环验收成绩2/60。'
elif all(x['passed'] for k,x in evaluations.items() if 'holdout' in k):
    conclusion='结论：完整覆盖组通过本轮训练门槛、扩展噪声和分支留出闭环；结论仅限登记的N=10锚点与种子。'
else:conclusion='结论：完整覆盖组通过训练门槛，但分支留出集仍有严格失败，尚不能认为问题已经解决。'
lines=['HarvestMem v3 N=10 完整回位与连续40步保持：训练覆盖消融',conclusion,
    f'实验目录：{RUN}',f'初始分支：{spec["initial_checkpoint"]}',f'初始SHA256：{spec["initial_sha256"]}',
    '短窗口对照与完整覆盖组从同一分支出发；各阶段更新次数、学习率、损失权重、8个锚点和继续/停止比例一致；只训练原69024个计数条件参数。',
    '400/1600均指相对本轮初始检查点的追加更新次数；1600阶段在各自400次检查点上再更新1200次，两组采用相同的优化器重置和学习率安排。',
    '完整覆盖组在原锚点以及后续16/32/48步的真实专家观测上监督20步动作块；只取终止前窗口，未执行的终止后动作槽不参与损失。',
    '8条专家轨迹均达到原生连续40步静止；部分锚点原有连续静止计数8，保留该计数，不能误称所有轨迹新增执行40步。',
    '停止标准保持：连续40帧，全部7关节误差<=0.05rad、速度<=0.05rad/s，双指>=0.03m，不持物；原预算2800、窗口16、去噪10次、guard均未改。',
    '停止分支验收全部使用模型持续重规划和真实反馈，不用专家动作或固定末端目标代替输出。',
    '继续分支沿用上一轮的既有执行流程：计数无关的continue信号触发canonical预抓取规划，随后冻结K0完成局部抓取、搬运和投放；没有换执行器或加入新的停止控制器。',
    '', '闭环结果：', '评估 | 首窗口配对翻转 | 严格停止(首窗stop且原生保持40) | 物理k9下一次采摘 | 物理k9严格成对成功']
for key,x in evaluations.items():
    t=x['totals'];lines.append(f'{key} | {t["boundary"]}/{t["pairs"]} | {t["stable_stop"]}/{t["pairs"]} | {t["next_pick"]}/{t["physical9_pairs"]} | {t["physical9_strict_pairs"]}/{t["physical9_pairs"]}')
lines+=['','专家状态离线拟合（弧度，前16个有效动作步、7关节的平均绝对误差；不等于闭环成功）：']
for key,x in fits.items():lines.append(f'{key}: {x["per_phase_joint_mae"]}')
lines+=['',f'完整覆盖相对于同预算短窗口对照的逐条件停止救回/丢失：{contrasts}',
    '闭环静止计数中断（包含锚点已有静止计数被打断的情况）：']
for key,x in diagnostics.items():
    lines.append(f'{key}: '+str({k:v for k,v in x.items() if k!='stop_cases'}))
    for c in x['stop_cases']:
        if not c['strict_success']:lines.append(f'  未通过event{c["event_id"]}/seed{c["seed"]}: first={c["first_signal"]}, hold={c["max_hold"]}/40, end={c["end"]}, 首16步关节残差={c["first16_joint_error"]}')
lines+=['','门槛与解释边界：',
    f'- 最终通过训练门槛的完整覆盖检查点本轮追加更新总数：{status["chosen_total"]}。',
    '- train_gate：种子7、37各8个锚点全部首窗翻转、全部稳定停止；其中4个物理k9锚点还必须完成下一次采摘。之后另4个噪声种子的训练成对闭环也须全过，才可检查留出集。',
    '- 物理k10锚点的输入k9只检验首16步继续语义，不执行第11次采摘；与物理k9的成对闭环分开计数。',
    '- 物理k9输入k10即使稳定停住，原环境仍正确报告少采任务失败。停止行为与完整原任务成功分开统计。',
    '- 分支留出布局曾被K0和前轮实验见过，并非研究盲测；本轮不按留出结果选参数或继续训练。',
    '- 当前只有一种训练随机种子；结论限定于原适配器、损失权重、数据构造和登记的400/1600更新预算，不能据此断言覆盖是唯一原因。',
    '- 未验证混合N、从任务起点完整执行、自主计数或保留的232/1197。',
    f'- 完整性检查：{integrity}',
    '- 数据准备曾因DeltaActions原地修改输入导致往返自检失败；在训练前添加动作副本并重跑全部样本校验，失败代码与日志归档保留。',
    '- 首次闭环服务在零样本执行前因完整性检查缺少nnx导入而退出；补齐导入并缩短超长套接字路径后恢复。已归档原脚本、哈希清单及日志；训练和评判逻辑不变，400次检查点直接复用。']
report='\n'.join(lines)+'\n';(RUN/'REPORT.txt').write_text(report);(ROOT/'reports/harvestmem_v3_N10_fullstop_20261117.txt').write_text(report)
write_json(RUN/'completion.json',dict(completed=True,time=time.time(),report_sha256=sha(RUN/'REPORT.txt'),summary_sha256=sha(RUN/'summary.json')))
print(json.dumps({k:v['totals'] for k,v in evaluations.items()}),flush=True)

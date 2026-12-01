import json
from pathlib import Path
p=Path(__file__).resolve().parent;d=json.loads((p/'result.json').read_text())
labels={'initial':'共同起点：上轮补样组','control':'原配额续训对照','rebalanced':'907重配额实验'}
lines=['N=10 当前补样检查点的907重配额同预算对照　2026-11-18','',
'两组均从同一当前补样组检查点出发，各追加400次更新。仅实验组907的停止分支改变采样；917、918、其他锚点及全部k9采样序列逐条一致。原生门槛不变。','',
'组别 | 种子 | 严格成对 | 首窗翻转 | 严格停止 | 实际下一颗入篮']
for arm in ('initial','control','rebalanced'):
    for r in d['evals'][arm]['train']['per_seed']:
        lines.append(f"{labels[arm]} | {r['seed']} | {r['strict_pairs']}/{r['pairs']} | {r['boundary']}/{r['pairs']} | {r['stop']}/{r['pairs']} | {r['actual_next_pick']}/{r['next_pick_total']}")
lines+=['','训练锚点完整结果。k9物理计数为9的四个锚点要求真实下一颗入篮；物理计数已为10的四个锚点改输k9，仅按既有协议检查首窗继续语义。k10必须首窗判停止并实际达到原生连续40步。',
'组别 | 锚点/种子 | 严格成对 | k10首窗 | 最长保持 | k10结局/执行步数 | k9首窗/结局']
for arm in ('control','rebalanced'):
    for c in d['evals'][arm]['train']['cases']:
        lines.append(f"{labels[arm]} | {c['event']}/{c['seed']} | {c['pair']} | {c['stop_signal']} | {c['hold']}/40 | {c['stop_end']}/{c['steps']} | {c['continue_signal']}/{c['continue_end']}")
lines+=['','907、917、918的停止保持对比。',
'锚点/种子 | 起点保持/严格停止 | 对照保持/严格停止 | 实验保持/严格停止']
for seed in (7,37):
    for event in (907,917,918):
        values=[]
        for arm in ('initial','control','rebalanced'):
            c=next(c for c in d['evals'][arm]['train']['cases'] if (c['event'],c['seed'])==(event,seed));values.append(f"{c['hold']}/40 / {c['stop_success']}")
        lines.append(f"{event}/{seed} | "+' | '.join(values))
lines+=['','907停止配额，均为400次曝光。',
'来源 | 原配额对照 | 重配额实验',
'完整回位 | 200 | 200',
'其中首窗/第16/32/48步 | 50/50/50/50 | 100/50/25/25',
'旧偏离纠偏 | 0 | 100',
'原L2边缘稳住 | 100 | 0',
'原L2边缘温和纠回 | 100 | 0',
'当前补样模型实际状态稳住 | 0 | 50，种子7/37各25',
'当前补样模型实际状态温和纠回 | 0 | 50，种子7/37各25',
'',
'两组batch16，每次8继续、8停止，总计6400个查询窗口曝光，其中继续3200、停止3200；每锚点每类400次。采样审计验证了对照组序列与上轮补样组序列一致，实验组除了907停止槽位以外与对照逐更新一致。旧样本值未改变，新样本只追加到公共样本库。有效动作不足20步的尾部沿用原掩码，不作为额外监督。',
'两组采用同一训练随机种子42、AdamW重新初始化、原学习率调度、损失权重和L2可训练参数白名单。每组仅400次更新，无补训或按结果加预算。只训练原L1输入下的计数分支及动作专家adaRMS条件投影；没有新增关节误差输入。','',
'新增专家标签的闭环验证。所有点都是真实16步查询边界，重放当前补样模型前缀并逐步核对q、qvel和保持计数，保留因果相机历史。',
'源噪声种子/查询步 | 类型 | 原有保持 | 专家接手后达到40所用步数']
for t in d['teachers']:lines.append(f"{t['seed']}/{t['offset']} | {t['kind']} | {t['initial_hold']} | {t['steps']}")
lines+=['稳住标签保持起始七关节实测位置；温和纠回按每步最大0.001rad的目标增量向标定休息位插值。已有正保持的轨迹逐步确认计数连续递增；全部9条专家轨迹均实际触发原生40。专家状态只用于监督标签，闭环验收不使用专家替换。',
f"公共样本库共有{len(d['bank']['records'])}个查询窗口，原有{d['bank']['original_records']}个，新增{len(d['bank']['records'])-d['bank']['original_records']}个。",'',
'离线专家动作拟合MAE，单位rad，不替代闭环验收。',
'907样本组 | 对照 | 实验']
for kind in d['training']['control']['fit']:
    lines.append(f"{kind} | {d['training']['control']['fit'][kind]:.6f} | {d['training']['rebalanced']['fit'][kind]:.6f}")
lines+=['','验收和留出集。']
if d['qualified']:
    lines.append('达到种子7、37各8/8并获得留出资格的组：'+', '.join(d['qualified']))
    lines.append('组别 | 留出噪声种子 | 严格成对 | 实际下一颗入篮')
    for arm in d['qualified']:
        for r in d['evals'][arm]['holdout']['per_seed']:lines.append(f"{labels[arm]} | {r['seed']} | {r['strict_pairs']}/{r['pairs']} | {r['actual_next_pick']}/{r['next_pick_total']}")
    failed=[(arm,c) for arm in d['qualified'] for c in d['evals'][arm]['holdout']['cases'] if not c['pair']]
    if failed:
        lines+=['','留出失败明细。','组别 | 锚点/种子 | k9首窗/结局 | k10首窗/保持/结局']
        for arm,c in failed:lines.append(f"{labels[arm]} | {c['event']}/{c['seed']} | {c['continue_signal']}/{c['continue_end']} | {c['stop_signal']}/{c['hold']}/40/{c['stop_end']}")
    if set(d['qualified'])=={'control','rebalanced'}:
        passed={arm:{(c['event'],c['seed']) for c in d['evals'][arm]['holdout']['cases'] if c['pair']} for arm in d['qualified']}
        lines+=['',f"同一留出锚点和噪声下，仅重配额实验通过：{sorted(passed['rebalanced']-passed['control'])}；仅原配额对照通过：{sorted(passed['control']-passed['rebalanced'])}。"]
else:lines.append('没有组达到两个种子各8/8，留出集未启动。')
lines+=['原生标准保持七关节各自距休息位≤0.05rad、速度≤0.05rad/s、双指开度≥0.03m、绿灯且未抓物，连续40步；首窗判定和实际入篮两步receipt均不变。',
'每组训练后验证门控关闭命令与原K0逐值一致，并在实际闭环继续核对门控关闭动作；非训练白名单参数保持不变。两组首批输入、噪声键和起点均一致，首批损失照实保留如下。','']
for arm in ('control','rebalanced'):
    t=d['training'][arm];lines.append(f"{labels[arm]} 首批损失 {t['first_loss']:.12f}，门控关闭命令核验{t['gate_off_command_rows']}行，检查点SHA256 {t['checkpoint_sha256']}")
lines+=['本轮仅比较一个预先固定的联合调整方案和一个训练随机种子。若结果改变，无法仅凭此对照拆分首窗增权、恢复旧纠偏和新增当前状态各自的贡献；正式泛化结论以达到门槛后独立留出验证为准。',
'共同起点SHA256 '+d['protocol']['initial_sha256'],
'远端目录 /media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_N10_L2_907_quota_20261118']
intro=[]
for arm in ('control','rebalanced'):
    train=d['evals'][arm]['train']['per_seed'];a=sum(r['strict_pairs'] for r in train);b=sum(r['pairs'] for r in train)
    hold=d['evals'][arm].get('holdout')
    result=f"留出严格成对{sum(r['strict_pairs'] for r in hold['per_seed'])}/{sum(r['pairs'] for r in hold['per_seed'])}" if hold else '未进入留出集'
    intro.append(f"{labels[arm]}：训练锚点严格成对{a}/{b}，{result}。")
if all(d['evals'][arm]['train']['passed'] for arm in ('control','rebalanced')):intro.append('两组都修复训练锚点并通过双种子门槛，因此本轮不能把训练集改善单独归因于重配额或新增样本。')
if set(d['qualified'])=={'control','rebalanced'}:
    scores={arm:sum(r['strict_pairs'] for r in d['evals'][arm]['holdout']['per_seed']) for arm in d['qualified']}
    if scores['rebalanced']<scores['control']:intro.append('本轮重配额实验的留出成功数更低，未显示额外收益；建议保留原配额续训检查点作为当前比较基线。该判断限于本轮固定训练种子与评估集合。')
lines[2:2]=intro+['']
(p/'harvestmem_v3_N10_L2_907_quota_20261118_report.txt').write_text('\n'.join(lines)+'\n')

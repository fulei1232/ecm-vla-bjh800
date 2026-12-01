"""Summarize the fixed experiment. No training or evaluation is launched here."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent.parent
STEM = 'harvestmem_v3_N10_L2_coverage_20261118'
def read(path):
    return json.loads(path.read_text())
spec = read(RUN/'protocol.json')
post = read(RUN/'post_status.json')
assert post['phase'] == 'complete', post
sampling = read(RUN/'sampling_audit.json')
batch = read(RUN/'batch_audit.json')
bank = read(RUN/'samples/audit.json')
training = {arm: read(RUN/'results'/f'{arm}_400_training.json') for arm in spec['arms']}
teachers = [read(p) for p in sorted((RUN/'teachers').glob('*.json'))]
evaluations = {}
for folder in sorted((RUN/'evals').iterdir()):
    if (folder/'summary.json').exists():
        s = read(folder/'summary.json')
        evaluations[folder.name] = dict(per_seed=s['per_seed'], passed=s['passed'],
            adapter_sha256=s['adapter_sha256'],
            pairs=[dict(pair_id=p['pair_id'], strict_success=p['strict_success'],
                **{key: {k: p[key][k] for k in ('event_id','noise_seed','physical_k','first_signal','end','strict_success','behavior_success','max_finish_streak','steps','off_policy_steps_checked','planner_calls','native_info')} for key in ('k9','k10')}) for p in s['pairs']],
            server_integrity=read(folder/'server_integrity.json'))
metrics = dict(protocol=spec, sampling=sampling, batch=batch,
    bank=bank, training={a:{k:v for k,v in t.items() if k not in ('records','projection_updates','exposures')} for a,t in training.items()},
    teachers=[{k:t[k] for k in ('event','seed','offset','kind','native_hold','steps','max_j1_speed')} for t in teachers],
    evaluations=evaluations, post=post)
trace907=[]
for arm in spec['arms']:
    folder=RUN/'evals'/f'{arm}_400_train_gate'
    for p in evaluations[folder.name]['pairs']:
        b=p['k10']
        if b['event_id'] != 907: continue
        trace=[json.loads(line) for line in (folder/'cases'/f"pair_{p['pair_id']:03d}_k10"/'steps.jsonl').read_text().splitlines()]
        first=trace[:16]
        trace907.append(dict(arm=arm,seed=b['noise_seed'],steps=len(trace),first_signal=b['first_signal'],max_hold=b['max_finish_streak'],
            first16_max_j1_speed=max(abs(x['qvel'][0]) for x in first),
            first16_end_error=[first[-1]['q'][j]-spec['rest'][j] for j in range(7)],
            joint_position_outside_steps=[sum(abs(x['q'][j]-spec['rest'][j])>.05 for x in trace) for j in range(7)]))
metrics['trace907']=trace907
for name in ('selection','rows'):
    p=RUN/'fresh'/f'{name}.json'
    if p.exists(): metrics['fresh_'+name]=read(p)
if 'fresh_rows' in metrics:
    fresh_by_id={r['id']:r for r in metrics['fresh_rows']['rows']}
    groups=[]
    for arm in post['qualified']:
        e=evaluations.get(f'{arm}_400_fresh_holdout')
        if not e: continue
        for seed in sorted({r['seed'] for r in fresh_by_id.values()}):
            pairs=[p for p in e['pairs'] if fresh_by_id[p['k10']['event_id']]['seed']==seed]
            picks=[p['k9'] for p in pairs if p['k9']['physical_k']==9]
            groups.append(dict(arm=arm,layout_seed=seed,strict_pairs=sum(p['strict_success'] for p in pairs),pairs=len(pairs),
                stop=sum(p['k10']['strict_success'] for p in pairs),next_pick=sum(p['strict_success'] for p in picks),next_pick_total=len(picks)))
    metrics['fresh_layout_metrics']=groups
labels={'control':'原采样对照','coverage':'覆盖实验'}
core_counts={a:sum(s['strict_pairs'] for s in evaluations[f'{a}_400_train_gate']['per_seed']) for a in spec['arms']}
lines=['N=10 L2 保留旧边缘并增加训练布局纠偏：固定400更新同预算对照', '',
    f"固定双种子严格成对：原采样对照{core_counts['control']}/16，覆盖实验{core_counts['coverage']}/16。获得扩展评估资格：{', '.join(post['qualified']) or '无'}。",
    ('覆盖方案没有保住全部固定锚点，本轮不采用该检查点；原采样对照继续作为比较基线。未对未通过组追加训练或提前测新布局。' if core_counts['coverage']<16 else '覆盖实验通过固定锚点门槛，扩展结果如下。'),
    '',
    '每组从当前原配额对照检查点出发，各400次更新；仅907停止槽位改变。1239仅用于先前诊断，本轮未训练或复测1239，未升L3。',
    '种子7、37各8/8是本轮扩展评估门槛；扩展噪声及新布局的成功率照实报告，不追加训练追求满分。','',
    '评估集合 | 组别 | 种子 | 严格成对 | 首窗翻转 | 严格停止 | k9实际下一颗入篮']
for name,e in evaluations.items():
    arm=name.split('_400_')[0];split=name.split('_400_')[1]
    for s in e['per_seed']:
        lines.append(f"{split} | {labels[arm]} | {s['seed']} | {s['strict_pairs']}/{s['pairs']} | {s['boundary']}/{s['pairs']} | {s['stop']}/{s['pairs']} | {s['next_pick']}/{s['next_pick_total']}")
lines += ['', '训练锚点907、917、918：', '组别 | 锚点/种子 | 严格成对 | 停止首窗 | 最长保持 | k9结局']
for arm in spec['arms']:
    for p in evaluations[f'{arm}_400_train_gate']['pairs']:
        a,b=p['k9'],p['k10']
        if b['event_id'] in (907,917,918):
            lines.append(f"{labels[arm]} | {b['event_id']}/{b['noise_seed']} | {p['strict_success']} | {b['first_signal']} | {b['max_finish_streak']}/40 | {a['end']}")
lines += ['', '所有失败明细：', '集合 | 锚点/种子 | k9首窗/结局 | k10首窗/最长保持/结局']
for name,e in evaluations.items():
    failures=[p for p in e['pairs'] if not p['strict_success']]
    if not failures: lines.append(name+'：无失败')
    for p in failures:
        a,b=p['k9'],p['k10']
        lines.append(f"{name} | {b['event_id']}/{b['noise_seed']} | {a['first_signal']}/{a['end']} | {b['first_signal']}/{b['max_finish_streak']}/40/{b['end']}")
lines += ['', '907既有轨迹的描述统计（未追加模拟，不构成单因素因果归因）：',
    '组别/种子 | 首16步J1最大绝对速度(rad/s) | 第16步J1位置误差(rad) | J1位置越界步数/总步数 | 最长保持']
for t in trace907:
    lines.append(f"{labels[t['arm']]}/{t['seed']} | {t['first16_max_j1_speed']:.6f} | {t['first16_end_error'][0]:+.6f} | {t['joint_position_outside_steps'][0]}/{t['steps']} | {t['max_hold']}/40")
lines += ['', '预算及监督：',
    '每组batch16，8继续+8停止，400更新，6400窗口曝光；每锚点每类400次。共享训练种子42和优化器/学习率/损失权重。',
    '对照907停止：200完整回位、100旧稳住、100旧温和纠回。',
    '实验907停止：200完整回位（其中原来的50次初始窗口换为限制J1速度的专家动作）、75旧稳住、75旧温和纠回、50新增纠偏。',
    '旧J4正侧/J6负侧关键3窗口各25次，共75次曝光保留；全部旧边缘窗口仍有正曝光。917、918、其他锚点与全部k9采样序列逐更新一致，原样本值未变。',
    f"共享样本库原有{bank['original_records']}窗口，现有{len(bank['records'])}窗口；新增{len(bank['records'])-bank['original_records']}。", 
    f"新增{len(teachers)}条专家轨迹均触发原生连续40步；慢J1初始专家最大实际J1速度为{next(t['max_j1_speed'] for t in teachers if t['kind']=='slow_j1'):.9f}rad/s。速度约束体现在专家标签中，未给模型闭环新增速度限制器。", 
    '新增状态来自训练布局907的既有模型实际轨迹，包括将越界和已越界查询状态；保留因果视觉历史，专家标签未替换模型验收动作。',
    '这是一次联合调整对照，不能分别归因于J1监督和新增纠偏；仅一个训练随机种子。', '',
    '判定保持不变：七关节距休息位各≤0.05rad、速度≤0.05rad/s、双指开度≥0.03m、绿灯且未抓物，连续40步；首窗判定、禁止停止后继续及实际入篮receipt2步均不变。',
    '每个物理k9锚点的k9输入要求实际再采一颗并入篮；物理已k10的锚点改输k9仅检查继续语义，不计作实际采摘成功。',
    '每组训练检查160行门控关闭动作与原K0逐值一致，实际闭环继续核对；其他参数与旧检查点完整性按运行审计验证。',
    f"共同起点 {spec['initial_checkpoint']}", f"起点SHA256 {spec['initial_sha256']}"]
for arm,t in training.items():
    lines.append(f"{labels[arm]} 更新数{t['updates']}；检查点SHA256 {t['checkpoint_sha256']}；首批损失{t['log'][0]['loss']:.12f}")
if 'fresh_selection' in metrics:
    lines += ['', '新布局预选规则：从布局种子6100000开始，取最先出现的3个N=10且不属于原200布局的几何；不按模型结果筛选，不替换失败布局。']
    for row in metrics['fresh_selection']['rows']:
        lines.append(f"布局{row['index']}：seed={row['seed']}，geometry={row['layout_sha256']}")
    lines.append('实际锚点覆盖：'+json.dumps(metrics.get('fresh_rows',{}).get('coverage'),ensure_ascii=False))
    lines.append('新布局逐布局结果：组别 | 布局种子 | 严格成对 | 严格停止 | 实际入篮')
    for g in metrics.get('fresh_layout_metrics',[]):
        lines.append(f"{labels[g['arm']]} | {g['layout_seed']} | {g['strict_pairs']}/{g['pairs']} | {g['stop']}/{g['pairs']} | {g['next_pick']}/{g['next_pick_total']}")
else: lines += ['', '本轮没有组获得扩展评估资格，因此未触碰新布局。']
lines += ['', '能力边界：当前仍为N=10、真值k输入、专家前缀锚点及既有采摘规划器辅助的局部闭环；尚未证明混合N泛化、自主计数或完整长程任务成功率。',
    '按用户要求不增加训练预算、不反复重测追满分。下一阶段可固定检查点与标准，扩大布局/状态/噪声覆盖，保留独立评估，并逐步接入自主计数记忆。',
    '远端实验目录 '+str(RUN)]
reports=ROOT/'reports';reports.mkdir(exist_ok=True)
(reports/(STEM+'_metrics.json')).write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
(reports/(STEM+'_report.txt')).write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:18]))

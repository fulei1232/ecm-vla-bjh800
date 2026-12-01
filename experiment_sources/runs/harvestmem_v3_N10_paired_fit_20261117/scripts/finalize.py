"""Summarize completed conditional diagnosis with integrity evidence."""
import subprocess
import time
from common import *
import numpy as np

status=json.loads((RUN/'status.json').read_text());assert status['phase']=='complete'
spec=json.loads((RUN/'protocol.json').read_text())
integrity={}
protected=json.loads((RUN/'protected.json').read_text())
assert all(sha(x['path'])==x['sha256'] for x in protected)
integrity['protected_sources_unchanged']=True
before=json.loads((RUN/'checkpoint_stats_before.json').read_text())
after=[{'path':str(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in CHECKPOINT.rglob('*') if p.is_file()]
assert before==after;integrity['K0_checkpoint_unchanged']=True
manifest=json.loads((RUN/'script_manifest.json').read_text())
integrity['registered_scripts_unchanged']=all(sha(x['path'])==x['sha256'] for x in manifest)
assert integrity['registered_scripts_unchanged']
occupier=subprocess.check_output(['ps','-p','1501965','-o','args='],text=True).strip()
assert '/workspace/gpu_occupy.py' in occupier;integrity['occupier_kept']=True
teachers=[json.loads(p.read_text()) for p in sorted((RUN/'teachers').glob('*.json'))]
assert all(t['all_correct'] and t['exact_anchor'] for t in teachers)
teacher_audit=dict(anchors=len(teachers),correct=sum(p['signal']==p['expected'] for t in teachers for p in t['pair']),
    guard_clipped_steps=sum(s['guard_clipped'] for t in teachers for p in t['pair'] for s in p['steps']),
    shortened=any(len(p['steps'])!=20 for t in teachers for p in t['pair']))
metrics={p.stem.removesuffix('_metrics'):json.loads(p.read_text()) for p in sorted((RUN/'results').glob('*_metrics.json'))}
# RM75B rest keyframe read from fruit_picking/agent.py during this diagnosis.
rest_q=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
for name,item in metrics.items():
    cases=[json.loads(l) for p in (RUN/'results').glob(name+'_execution_*.jsonl') for l in p.read_text().splitlines()]
    item['guard_clipped_steps']=sum(s['guard_clipped'] for c in cases for s in c['steps'])
    item['terminated_steps']=sum(s['terminated'] or s['truncated'] for c in cases for s in c['steps'])
    item['uncertain_details']=[]
    for c in cases:
        if c['signal']=='uncertain':
            error=abs(np.asarray(c['steps'][-1]['feedback']['q'][:7])-rest_q)
            item['uncertain_details'].append(dict(event_id=c['event_id'],noise_seed=c['noise_seed'],input_k=c['input_k'],
                away_m=c['away_m'],near_rest=c['near_rest'],max_rest_joint_error_rad=float(error.max()),max_error_joint=int(error.argmax()+1)))
training={}
for arm in spec['stages']:
    path=RUN/'results'/f"{arm['name']}_training.json"
    if path.exists():
        item=json.loads(path.read_text());assert item['base_before']==item['base_after'] and item['gate_off_exact']
        training[arm['name']]={k:v for k,v in item.items() if k!='log'}
initial=np.load(RUN/'checkpoints/paired400_step000.npz')
for name in training:
    other=np.load(RUN/'checkpoints'/f'{name}_step000.npz')
    assert set(initial.files)==set(other.files) and all(np.array_equal(initial[k],other[k]) for k in initial.files)
integrity['all_arms_same_initial_parameters']=True
integrity['gate_off_scope']='same process, fixed four train inputs (two anchors x two k), same noise seed7, before and after training; token arm additionally compared to original injection before patch'
report=['HarvestMem v3 N=10 小样本成对拟合诊断',f'Run: {RUN}',
    '结果：四个预定方案均未达到两个噪声种子各自通过的训练门槛，未进入留出集评估。',
    '零分支基线：0/8、0/8；原位置400步：1/8、2/8；原位置1600步：8/8、7/8；原位置10倍峰值学习率400步：8/8、7/8；动作token注入400步：0/8、1/8。',
    '解释：成对监督配合更强训练已使原L1接口在15/16个锚点-噪声组合上正确翻转；不能再把失败概括成k通路完全无效。',
    '原位置两个强训练方案的唯一失败均为event907、noise37、k10的不确定停止；既未达到向静止位移动0.5mm的条件，也未满足7个机械臂关节距离静止位均不超过0.05rad。',
    '替换为动作token注入在本次相同400步高学习率预算下更差；这不是对所有注入位置或训练预算的穷尽结论。',
    '训练：2个布局，clean/DART各取真实k9和k10，共8个锚点、16个成对动作样本。',
    '每对图像、历史、指令和物理起点相同；只改模型输入k及监督动作。N和环境计数均不改。',
    '继续标签来自现有canonical_v31规划器，停止标签来自返回静止位插值；均执行原guard验证20步。',
    '训练集两个噪声种子7、37分别验收；每种子8/8正确翻转才通过。留出集仅在训练通过后评估。',
    '全部K0权重冻结，仅训练69,024参数；每个诊断臂从相同零输出分支初始化。','']
for name,item in metrics.items():
    report.append(f'{name}: passed={item["passed"]}; normalized_action_MAE8={item["MAE8"]:.8g}')
    for seed,x in item['per_seed'].items():
        report.append(f'  seed{seed}: 正确翻转{x["boundary_correct"]}/{x["pairs"]}; continue召回{x["continue_recall"]:.1%}; stop召回{x["stop_recall"]:.1%}; uncertain{x["uncertain_rate"]:.1%}; transitions={x["transitions"]}')
    for d in item['uncertain_details']:report.append(f'  uncertain细节：{d}')
for name,x in training.items():
    report.append(f'{name}: steps={x["updates"]}, peak_lr={x["arm"]["peak_lr"]}, position={x["arm"]["position"]}, residual_norms={x["residual_norms"]}, delta_residual={x["residual_difference_norm"]:.8g}; frozen_hash={x["base_after"]["sha256"]}; gate_off_exact=True')
chosen=status['chosen']
report+=['',f'首个训练通过的方案：{chosen["name"] if chosen else "无；全部预定诊断臂已执行，未打开留出集动作/图像"}。',
    f'专家标签审计：{teacher_audit}',f'完整性：{integrity}',
    '局限：这是固定16步动作窗口；没有完整闭环成功率。只有2个训练布局，不能证明混合N或跨N比较能力。',
    '留出布局此前被K0训练及上一轮L1评估使用，仅是本分支训练的留出集，不是全研究盲测。',
    '没有k=11停止侧测试；没有解冻主干；没有读取保留的232/1197轨迹。']
payload=dict(protocol_sha256=sha(RUN/'protocol.json'),status=status,teacher_audit=teacher_audit,integrity=integrity,training=training,metrics=metrics)
write_json(RUN/'summary.json',payload)
(RUN/'REPORT.txt').write_text('\n'.join(report)+'\n')
(ROOT/'reports/harvestmem_v3_N10_paired_fit_20261117.txt').write_text('\n'.join(report)+'\n')
write_json(RUN/'completion.json',dict(completed=True,time=time.time(),chosen=chosen,report_sha256=sha(RUN/'REPORT.txt'),summary_sha256=sha(RUN/'summary.json')))
print(json.dumps(dict(chosen=chosen,teacher_audit=teacher_audit,integrity=integrity)),flush=True)

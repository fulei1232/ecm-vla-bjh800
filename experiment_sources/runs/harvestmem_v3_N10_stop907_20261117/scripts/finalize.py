"""Evidence-backed stop diagnosis and conditional holdout report."""
import subprocess,time
from common import *
import numpy as np

spec=json.loads((RUN/'protocol.json').read_text())
status=json.loads((RUN/'status.json').read_text());assert status['phase']=='complete' and status['chosen']
stage=status['chosen']['name']
train=json.loads((RUN/'results'/f'{stage}_train_metrics.json').read_text())
assert all(x['boundary_correct']==8 and x['pairs']==8 for x in train['per_seed'].values())
holdout=json.loads((RUN/'results'/f'{stage}_holdout_metrics.json').read_text())
training=json.loads((RUN/'results'/f'{stage}_training.json').read_text());training.pop('log')
assert training['base_before']==training['base_after'] and training['gate_off_exact'] and training['loss_component_equivalence']
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'protected.json').read_text()))
assert all(sha(x['path'])==x['sha256'] for x in json.loads((RUN/'script_manifest.json').read_text()))
stats=[{'path':str(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in CHECKPOINT.rglob('*') if p.is_file()]
assert stats==json.loads((RUN/'checkpoint_stats_before.json').read_text())
a=np.load(spec['initial_checkpoint']);b=np.load(RUN/'checkpoints'/f'{stage}_step000.npz')
assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
assert '/workspace/gpu_occupy.py' in subprocess.check_output(['ps','-p','1501965','-o','args='],text=True)
integrity=dict(K0_frozen=True,protected_sources_unchanged=True,checkpoint_unchanged=True,registered_scripts_unchanged=True,
    warm_start_exact=True,loss_component_equivalence=True,gate_off_fixed_four_inputs_exact=True,occupier_kept=True,
    thresholds_unchanged=spec['decision_spec']==json.loads((PARENT/'protocol.json').read_text())['decision_spec'])
assert integrity['thresholds_unchanged']
train_pass_time=(RUN/'train_pass.json').stat().st_mtime_ns
integrity['holdout_started_after_train_pass']=all(
    (RUN/'teachers'/f"event_{row['id']:04d}.json").stat().st_mtime_ns>train_pass_time for row in spec['holdout'])
assert integrity['holdout_started_after_train_pass']
rest=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
def cases_at(root,variant):
    return [json.loads(l) for p in (root/'results').glob(variant+'_execution_*.jsonl') for l in p.read_text().splitlines()]
old=cases_at(PARENT,'lr400_train');new=cases_at(RUN,stage+'_train')
teacher=json.loads((RUN/'teachers/event_0907.json').read_text())['pair'][1]
stop={}
for name,cases in [('before',old),('after',new)]:
    stop[name]={}
    for c in cases:
        if c['event_id']==907 and c['input_k']==10:
            assert c['anchor']==teacher['anchor']
            cmd=np.asarray([s['command'][:7] for s in c['steps']]);measured=np.asarray([s['feedback']['q'][:7] for s in c['steps']])
            stop[name][str(c['noise_seed'])]=dict(signal=c['signal'],away_m=c['away_m'],near_rest=c['near_rest'],
                j5_error_rad=float(measured[-1,4]-rest[4]),max_joint_error_rad=float(abs(measured[-1]-rest).max()),
                tracking_MAE_per_joint_rad=abs(measured-cmd).mean(0).tolist(),commands=cmd.tolist(),measured=measured.tolist())
causal={}
for name in ['repeat_original37','expert_j5','seed7_j2','seed7_j4','seed7_j2_j4','seed7_j5']:
    x=json.loads((RUN/'diagnostics'/f'{name}.json').read_text())
    causal[name]={k:x[k] for k in ['signal','away_m','near_rest','diagnostic_only','not_acceptance']}
probe=json.loads((RUN/'diagnostics/model_probe.json').read_text())
requests=json.loads((RUN/'results/convergence_predictions.json').read_text())['requests']
convergence=[]
for c in sorted(cases_at(RUN,'convergence'),key=lambda c:c['request_id']):
    req=requests[c['request_id']]
    convergence.append(dict(steps=req['denoising_steps'],noise_seed=c['noise_seed'],signal=c['signal'],away_m=c['away_m'],
        j5_error_rad=c['steps'][-1]['feedback']['q'][4]-rest[4],not_acceptance=True))
assert len(convergence)==6
for label,metrics in [('train',train),('holdout',holdout)]:
    cases=cases_at(RUN,stage+'_'+label)
    assert len(cases)==metrics['windows'] and all(len(c['steps'])==16 for c in cases)
    metrics['guard_clipped_steps']=sum(s['guard_clipped'] for c in cases for s in c['steps'])
    metrics['guard_projection_steps']=sum(s['guard_projection'] for c in cases for s in c['steps'])
    metrics['terminated_steps']=sum(s['terminated'] or s['truncated'] for c in cases for s in c['steps'])
teachers=[json.loads(p.read_text()) for p in (RUN/'teachers').glob('*.json')]
assert len(teachers)==20 and all(t['all_correct'] and t['exact_anchor'] for t in teachers)
summary=dict(protocol_sha256=sha(RUN/'protocol.json'),training=training,train=train,holdout=holdout,
    final_checkpoint=dict(path=str(RUN/'checkpoints'/f'{stage}_step0400.npz'),sha256=sha(RUN/'checkpoints'/f'{stage}_step0400.npz')),
    stop907=stop,causal_diagnostics=causal,convergence_diagnostics=convergence,normalization_probe=probe,integrity=integrity)
write_json(RUN/'summary.json',summary)
report=['HarvestMem v3 N=10 停止锚点907：逐步诊断与修正',f'Run: {RUN}',
    f'Checkpoint: {RUN}/checkpoints/{stage}_step0400.npz',
    '验收条件保持原样：16步执行窗口，continue距离增量>=20mm且朝向目标；stop距离增量<=-0.5mm，或7关节均在静止位0.05rad内且距离增量<20mm。',
    '训练集8锚点、2布局、clean/DART；种子7和37分别8/8后才读取本轮留出集动作。留出集12锚点、3布局。','']
for name,m in [('训练',train),('留出',holdout)]:
    for seed,x in m['per_seed'].items():report.append(f'{name} seed{seed}: 正确翻转{x["boundary_correct"]}/{x["pairs"]}; continue召回{x["continue_recall"]:.1%}; stop召回{x["stop_recall"]:.1%}; uncertain{x["uncertain_rate"]:.1%}; gate={x["passed"]}')
    report.append(f'{name}: {m["windows"]}个窗口，每窗口16步；guard裁剪{m["guard_clipped_steps"]}步、投影{m["guard_projection_steps"]}步，提前结束/截断{m["terminated_steps"]}步。')
    for pair in m['pairs']:
        if not pair['correct']:
            report.append(f'  未翻转: event{pair["event_id"]}, seed{pair["noise_seed"]}, k9={pair["k9"]}, k10={pair["k10"]}, away9={pair["away9"]*1000:.3f}mm, away10={pair["away10"]*1000:.3f}mm')
report+=['','定位证据：',
    '1. 模型第5关节回正指令本身不足，实际关节基本跟随指令；原缓存动作重放逐步完全一致。',
    '   锚点J5误差为-0.068796rad；专家第7步指令已回正，第16步实测误差-0.000174rad。原seed37第16步指令误差-0.057007rad，实测-0.056615rad，整窗跟踪MAE仅0.001232rad。',
    '2. 只替换专家第5关节指令，原失败即可通过接近静止位条件；替换成功种子的第2或第4关节，则通过距离条件。第5关节偏差与其他关节的噪声变化是两个叠加因素。',
    '   两个种子的指令差异MAE：J2=0.021743rad，J4=0.019388rad，J5=0.003499rad。原seed7的J5误差比seed37更大，但TCP距离减少11.940mm而通过；seed37仅减少0.014mm，且关节容差也未通过。',
    f'3. 归一化动作回环最大误差{probe["roundtrip_error"]:.3g}，状态对齐误差{probe["state_error"]:.3g}；10/20/40去噪步数下，冻结模型seed37均未通过，单纯增加积分步数没有解决。',
    '4. 原flow loss平均32个维度，其中24维不执行。修正继续冻结K0，仅微调原69,024参数分支：真实8维加权flow loss，停止时第5关节权重8，前16步权重1、末4步0.25，每样本归一化。',
    '5. 从原lr400检查点继续400步，峰值学习率1e-4；没有增加状态输入、替换验收动作、修改噪声种子或放宽门槛。加权与继续训练共同改变，未单独做同预算无加权续训对照，故不把加权声明为唯一训练原因。','']
for name,values in stop.items():
    for seed,x in values.items():report.append(f'907 {name} seed{seed}: {x["signal"]}, away={x["away_m"]*1000:.6f}mm, J5误差={x["j5_error_rad"]:.6f}rad, 最大关节误差={x["max_joint_error_rad"]:.6f}rad, near_rest={x["near_rest"]}')
report+=['',f'完整性：{integrity}',
    f'总体归一化MAE8：原lr400为0.01598312，本轮为{training["MAE8"]:.8f}；总体均值没有改善，关键执行关节及语义翻转改善。',
    '修正后907的seed37仍未通过TCP距离减少条件，而是所有7关节进入原有0.05rad容差后通过。噪声差异没有消失；当前证据限于固定的两个种子。',
    '907最终关节容差余量（0.05减最大绝对关节误差）：seed7为0.001146rad，seed37为0.009940rad。seed7同时满足距离条件，但不据此推断其他噪声种子也都能通过。',
    '去噪对照的新进程/batch4与原batch8预测最大指令差约0.00139rad；10步的语义结果一致。10/20/40步比较在同一探针进程内完成。',
    '关节替换和去噪步数对照仅用于诊断，不计入验收。验收全部使用模型原始10步去噪输出和原guard。',
    '范围：只检查N=10、k9/10的固定窗口；未运行完整闭环或混合N/同侧稳定性测试。留出布局曾被K0训练及更早L1评估使用，属于计数分支训练留出，不是全研究盲测。']
(RUN/'REPORT.txt').write_text('\n'.join(report)+'\n')
(ROOT/'reports/harvestmem_v3_N10_stop907_20261117.txt').write_text('\n'.join(report)+'\n')
write_json(RUN/'completion.json',dict(completed=True,time=time.time(),report_sha256=sha(RUN/'REPORT.txt'),summary_sha256=sha(RUN/'summary.json')))
print(json.dumps({'train':train['per_seed'],'holdout':holdout['per_seed'],'integrity':integrity}),flush=True)

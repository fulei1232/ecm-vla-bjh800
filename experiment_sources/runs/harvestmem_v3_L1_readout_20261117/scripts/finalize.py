"""Write a bounded results report after every required stage has finished."""
import hashlib
import json
import subprocess
import time
from common import *

results=json.loads((RUN/'offline_results.json').read_text())
gate=json.loads((RUN/'offline_gate.json').read_text())
spec=json.loads((RUN/'protocol.json').read_text())
assert json.loads((RUN/'diagnosis_status.json').read_text())['complete']
if gate['mixed_N_passed'] or gate['single_N10_passed']:
    assert (RUN/'closed_loop_results.json').exists(),'A passing arm still requires its authorized paired closed-loop'
else:
    assert (RUN/'closed_not_run.json').exists()
integrity={'time':time.time(),'protocol_sha256':sha(RUN/'protocol.json'),'protected':[]}
assert integrity['protocol_sha256']=='51bd200db8cc53a4e4f4b470f15dfd3b424a26c4b4199ccde7fdac56aa9c0380'
for item in json.loads((RUN/'protected.json').read_text()):
    ok=sha(item['path'])==item['sha256'];assert ok,item['path']
    integrity['protected'].append({'path':item['path'],'unchanged':ok})
stats=json.loads((RUN/'checkpoint_stats_before.json').read_text())
for item in stats:
    s=Path(item['path']).stat();assert s.st_size==item['size'] and s.st_mtime_ns==item['mtime_ns'],item['path']
integrity['K0_disk_files_size_mtime_unchanged']=len(stats)
integrity['disk_weight_full_rehash']=False
geometry=json.loads((RUN/'expert_anchor_geometry_audit.json').read_text())
integrity['expert_anchor_geometry']={k:v for k,v in geometry.items() if k!='rows'}
assert geometry['anchors']==254 and geometry['max_fruit_position_error']==0 and geometry['max_finger_error']==0 and geometry['all_count_attached_present_match']
integrity['optimizer_updates']={arm:json.loads((RUN/f'{arm}_training_complete.json').read_text())['optimizer_updates'] for arm in spec['arms']}
integrity['source_hashes']={p.name:sha(p) for p in sorted((RUN/'scripts').glob('*.py'))}
integrity['occupier']=subprocess.run(['ps','-p','1501965','-o','pid=,args='],capture_output=True,text=True).stdout.strip()
assert '/workspace/gpu_occupy.py' in integrity['occupier']
integrity['gpu']=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout
write_json(RUN/'integrity_final.json',integrity)

def pct(x):return '未覆盖' if x is None else f'{100*x:.2f}%'
def pair_value(d):return f"{d['correct']}/{d['total']}（{pct(d['rate'])}）" if d['total'] else '未覆盖'
lines=['HarvestMem v3：混合 N 的 L1 与单一 N=10 诊断结果',
       '日期：2026-11-17；服务器：bja100-4。',
       f'证据目录：{RUN}', '',
       '本轮执行与停点',
       '两组均完成400次优化器更新，global batch=16，4张A100，每卡batch=4，seed=42。',
       '仅训练69,024参数计数分支；K0/11999全冻结。stop/continue各50%，原flow loss。',
       'AdamW：warmup20，峰值5e-5，末端5e-6；不使用EMA。固定最终step400，不用holdout选检查点或反调阈值。',
       '训练前已保存protocol.json、样本划分和抽样序列；两组K0全部3,441,899,024参数的内存SHA256训练前后完全一致。',
       '混合N训练池1040个决策点，实际抽到1020个不同事件；N=10训练池260个，全部抽到。两组均6400次抽样，每批8个stop/8个continue，初始化逐值一致。holdout分别254和60点。',
       '混合N的干预为80个锚点（20布局、40条clean/DART轨迹）；单一N=10为12个锚点（3布局、6条轨迹），不把锚点数量当作独立布局数量。',
       'holdout按布局与分支训练隔离，但这些布局此前已被基座见过；不作为全研究周期盲测。', '',
       '固定实际运动窗口结果']
for arm,title in [('baseline','K0基线'),('mixed_N','混合N L1'),('single_N10','单一N=10 L1')]:
    x=results[arm];n=x['natural']
    lines += [f"{title}：n={n['n']}，continue召回={pct(n['continue_recall'])}，stop召回={pct(n['stop_recall'])}，不确定/未完成窗口率={pct(n['uncertain_rate'])}。",
              f"  混淆统计：{json.dumps(n['confusion'],ensure_ascii=False)}",
              f"  实际固定窗口{x['actual_windows']}个，实际模型命令{x['actual_commands']}条，短于16步窗口{x['shortened_windows']}个。"]
    if arm!='baseline':
        p=x['interventions']
        sensitivity=x['boundary_actual_sensitivity']
        lines += [f"  k=N-1→N，双端语义均正确的边界翻转：{pair_value(p['boundary_correct'])}。",
                  f"  同侧决策标签保持一致：继续侧{pair_value(p['same_continue_consistent'])}；停止侧{pair_value(p['same_stop_consistent'])}。",
                  f"  同侧两端语义均正确（预登记门槛）：继续侧{pair_value(p['same_continue_correct'])}；停止侧{pair_value(p['same_stop_correct'])}。",
                  f"  固定k=2、指令N=2→3的语义翻转：{pair_value(p['prompt_flip_correct'])}。",
                  (f"  其中物理k也等于2的描述性子集：{pair_value(x['prompt_flip_physical_k2'])}；其余指令干预锚点的输入k=2与实际历史计数不一致，属于更强的反事实输入。" if arm=='mixed_N' else '  单一N=10不实施跨N指令诊断。'),
                  f"  离线门槛通过：{x['passed']}；逐项结果：{json.dumps(x['gates'],ensure_ascii=False)}"]
        lines += [f"  k干预到实际前四步：命令非零变化{sensitivity['actual_command_nonzero']}/{sensitivity['pairs']}，关节反馈非零变化{sensitivity['joint_feedback_nonzero']}/{sensitivity['pairs']}；最大关节反馈差{sensitivity['measured_joint_first4_max_rad']:.9g} rad，最大TCP差{1000*sensitivity['measured_tcp_first4_max_m']:.9g} mm。配对完整初态逐值一致={sensitivity['anchor_exact']}。"]
lines += ['', '判定口径与边界',
    '边界翻转要求同一个锚点、同观测/历史/噪声，k=N-1判continue且k=N判stop；两端都正确才算一次。',
    '同侧标签不变与同侧语义正确分开报告，避免把稳定地做错也算作计数读取通过。',
    '计数输入支持0..10，因此N=10的10→11停止侧对照未覆盖；没有截断或伪造k=11。',
    '固定k改变N只改变模型指令；仿真场景、目标N和原结束规则不改。',
    '每个窗口先回放原专家动作恢复锚点，再执行最多16条已保存预测命令；不在窗口中重新查询策略，不是完整任务闭环。',
    '关节/TCP锚点与原记录误差均要求<1e-6；保留真实guard、反馈、提前终止与完整前四步。',
    '另对全部254个基线锚点核对原始GT：果实位置和双指开度最大误差均为0，计数、attached、present均完全匹配。',
    '为减少无用渲染，固定动作回放不生成新图像；在train episode0的前缀+16步K0动作上，已与完整渲染逐值核对关节/速度/TCP/果实/计数/结束计时/guard。',
    'GT k仅用于明确的读取上限；自主事件计数器未接入。候选与planner仍使用既有几何，本轮不证明完整感知。', '',
    '门控保持与跨进程限制']
for arm in spec['arms']:
    p=json.loads((RUN/f'{arm}_predictions.json').read_text())['checks']
    diffs=p['boundary_command_differences']
    lines += [f"{arm}：同进程gate=false的完整预测逐值保持={p['all_holdout_gate_off_exact']}；独立基线进程的命令最大差异={p['separate_baseline_process_command_max_difference']:.9g}。",
              f"  k边界干预前四步命令非零变化{sum(d['command_first4_max']>0 for d in diffs)}/{len(diffs)}，最大变化{max(d['command_first4_max'] for d in diffs):.9g}；混合关节/夹爪控制量不能统一解释为角度。"]
lines += ['独立基线进程的数值差异单独披露，不把跨进程逐步差异归因于分支；主要k/N干预在同一模型进程内匹配。', '', '训练集固定权重诊断']
fit=json.loads((RUN/'training_fit_diagnosis.json').read_text())
for arm,x in fit.items():
    z,t=x['loss']['zero'],x['loss']['trained']
    lines += [f"{arm}：固定train样本{len(x['train_event_ids'])}个；flow loss {z['flow_loss_mean']:.9g}→{t['flow_loss_mean']:.9g}（下降{100*(1-t['flow_loss_mean']/z['flow_loss_mean']):.2f}%）；8维归一化动作MAE {z['normalized_action_MAE8_mean']:.9g}→{t['normalized_action_MAE8_mean']:.9g}。",
              f"  分支各参数张量梯度均有限且非零={all(v>0 for v in x['trained_gradient_norms'].values())}。诊断无优化器更新，不参与检查点选择。"]
if not gate['mixed_N_passed'] and not gate['single_N10_passed']:
    lines += ['', '最终停点与解释',
        '两组L1均未通过预登记离线门槛，因此未启动配对完整闭环，也未进入L2/L3。固定锚点的动作窗口已经完成，不能写成闭环成功率。',
        '若普通专家锚点预测很好而反事实边界未通过，说明这些样本上的自然准确率不足以证明模型读取了k。',
        '单一N诊断同样未通过，不能把混合N失败只归因于k与N的比较；接口连通、非零梯度和小幅loss下降也不能替代语义动作证据。',
        '现有成功示范中的k仍与原历史/时间/动作进度相关；本轮没有加入反事实动作监督。因此当前结果无法区分监督激励不足、400步训练强度不足和L1条件接口容量限制。',
        '本轮只支持“该固定L1配置与预算未通过”；不支持“VLA不能读取计数”。后续需先审阅监督、训练强度及条件作用幅度，再决定下一轮预算或是否进入L2。']
lines += ['', '完整性、尝试记录与复查入口',
    f"原K0检查点{len(stats)}个文件大小与mtime未变；没有重新全量哈希磁盘权重。受保护源码、场景规则、划分和元数据哈希全部匹配。",
    '232/1197的轨迹、图像、动作与预测未用于本轮训练、评估或调参。原占卡PID1501965保持运行。',
    '首次启动因配置相对路径退出，第二次因计数数组类型检查退出，均发生在首次优化器更新前；attempts目录保留原日志和脚本。',
    '自动审批一度将固定动作窗口识别为提前闭环并拒绝；补充AST范围核查、确认无在线策略查询后放行。完整任务闭环门槛未改变。',
    '主要证据：protocol.json、offline_results.json、offline_gate.json、training_fit_diagnosis.json、integrity_final.json。',
    '训练过程：mixed_N_training.json、single_N10_training.json；最终分支：checkpoints/*_step400.npz。',
    '全部请求、预测与实际反馈：*_predictions.json、*_predictions.npz、*_execution_*.jsonl。',
    '每个N/k、clean/DART与布局分层结果见offline_results.json。所有失败和不确定均保留。']
report='\n'.join(lines)+'\n'
(RUN/'REPORT.txt').write_text(report)
destination=ROOT/'reports/harvestmem_v3_L1_readout_results_20261117.txt'
assert not destination.exists()
destination.write_text(report)
write_json(RUN/'completion.json',dict(status='L1_offline_failed_stopped_before_closed_loop' if not gate['mixed_N_passed'] and not gate['single_N10_passed'] else 'paired_closed_loop_complete',
    report=str(destination),report_sha256=sha(destination),optimizer_updates=integrity['optimizer_updates'],
    protocol_sha256=integrity['protocol_sha256'],time=time.time()))
print(destination)

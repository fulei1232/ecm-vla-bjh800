import json,hashlib,subprocess,zipfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla');R=ROOT/'runs/harvestmem_v3_S2_count_event_train_20261117';D=ROOT/'runs/harvestmem_v3_S2_count_event_rootcause_20261117';OLD=ROOT/'runs/harvestmem_v3_S2_count_semantic_20261116'
def read(n):return json.loads((D/(n+'.json')).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
labels=read('label_alignment');events=read('event_timing');native=[e for e in events if e['step']==200];loss=read('loss_weight_audit')
summary={'trajectories':len(labels),'frames':sum(x['frames'] for x in labels),'unique_events':len(native),'events_without_front_visibility':sum(e['front_visible_at_event']==0 for e in native),'front_last_visibility_lead_range':[min(e['event']-e['last_front_visible_before_event'] for e in native),max(e['event']-e['last_front_visible_before_event'] for e in native)],'open_gate_lead_range':[min(e['opening_lead'] for e in native),max(e['opening_lead'] for e in native)],'test232_and1197_used':False,'training_updates':0}
original=json.loads((OLD/'source_hashes_before_closed_loop.json').read_text());new=json.loads((R/'checkpoint_sha256.json').read_text());assert all(sha(p)==h for p,h in original.items());assert all(sha(R/'checkpoints'/p)==h for p,h in new.items())
occupiers=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:args=(p/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
 except OSError:continue
 if '/workspace/gpu_occupy.py' in args:occupiers.append(int(p.name))
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
audit={'checked_utc':datetime.now(timezone.utc).isoformat(),'original_files_unchanged':len(original),'event_checkpoints_unchanged':len(new),'occupier_pids':occupiers,'gpu_snapshot':gpu,'compute_apps_snapshot':apps,'diagnostic_device':'cpu','occupier_stopped':False,'actor_loaded':False,'optimizer_updates':0}
assert occupiers and len(set(x.split(',')[0] for x in apps.strip().splitlines()))==4
(D/'resource_and_integrity_audit.json').write_text(json.dumps(audit,indent=2));(D/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2))
report=f'''Count事件漏记/提前写入：根因诊断与待讨论的最小方案
日期：2026-11-17

结论
标签和时间索引没有发现工程错误，计数寄存器及防重实现也按设计工作。当前主要问题是：事件头没有使用已有的wrist放果观测，学习到的单帧信号对动作/视觉时序变化不稳；损失设计又稀释了关键的“还没入篮”负样本；写入门只确认夹爪松开，无法补足入篮确认。
这轮只在CPU上固定权重诊断，没有训练、改模型或执行闭环。未读取232/1197的数据或预测，未用它们选择参数。轨迹87只作指定失败诊断，未纳入训练或选择检查点。

一、标签：物理定义与同帧对齐正确
检查训练11条、验证3条及指定轨迹87，共{summary['trajectories']}条、{summary['frames']}帧。既核对counts与同帧GT，又直接用果实三维位置和原场景篮子边界重算in_basket，未发现差异。夹爪状态与同帧GT逐帧一致；策略记录的关节状态也逐帧一致，原回放的相机/状态查询哈希核验记录保留。
当前计数定义没有改：present且在原物理篮内且不是风落果；入篮事件取计数增加的第一帧。专家轨迹的配对观测边界通常比物理事件晚5帧，它仅用于配对/决策窗口检查，没有被误拿来训练事件标签。代码先执行动作，再取得相机和物理快照，两者属于同一控制时刻。
真实标签正确，不代表“只在一帧给正类、下一帧立刻给负类”就是稳定的学习目标。

二、轨迹87：识别错位/过弱，不是有效事件被写入器吞掉
第一次：真实入篮165帧；峰值在158帧，ADD=0.652，此时仍夹着果实，松开门拒绝。真正入篮及其后4帧内最大ADD仅0.067。
第二次：真实入篮305帧；峰值在297帧，ADD=0.397，没有达到0.5；真正入篮及其后4帧最大ADD仅0.099。
用真实事件脉冲替换模型输出，保持全部写入条件不变，165/305帧均能正确写入，最终计数2。
保持模型输出不变，仅在诊断中移除“已松开”条件，只会在158帧提前写入一次，第二次仍漏。说明放宽写入条件不能解决它，且会接受夹着果实的错误信号。此消融没有修改在线脚本。

三、其他轨迹提前写入：信号前沿与写入条件叠加
不用232/1197，训练和验证记录已经复现问题：expert_0物理入篮159/292，step200却写在158/291；验证expert_214入篮157/289，写在155/287；验证val_hold207首次入篮230，写在227。
这批样本的事件峰值经常仍落在正确时刻，但上升沿提前越过0.5，写入器立即接受。核对{len(native)}次事件，松开门比物理入篮早{summary['open_gate_lead_range'][0]}–{summary['open_gate_lead_range'][1]}帧，因此它本来就不是“已经入篮”的充分条件。
去掉写入门会增加错误；只延迟固定3帧也不可靠，因为已有训练记录存在2帧差距，且延迟不能修复87的弱信号。不可用测试结果选固定延迟或调阈值。

四、两项更深的原因
1. 独立事件头遗漏了已有的局部观测。
当前输入只有front的16个冻结视觉特征块及关节/夹爪状态，没有wrist。原场景本就把篮子放在front视野之外。检查到的{len(native)}次物理入篮，目标果实front_pixels全部为0，最后可见时刻距入篮有{summary['front_last_visibility_lead_range'][0]}–{summary['front_last_visibility_lead_range'][1]}帧。
已逐帧查看87和验证214的原始前视/手腕图像：前视主要是树和背景；wrist能看到果实仍在夹爪中、松开以及下落的连续过程。这是现成但未接入的证据，不需要加相机或改场景。
固定权重的局部输入冻结检查也显示信号敏感：87只冻结入篮附近的前视特征，入篮后概率可由0.067/0.099变为约0.908；冻结机械臂关节则仍约0.061/0.090。输入冻结可能超出真实分布，因此它只能说明视觉时序信号影响很大，不能当成修复成功，也不支持直接去掉视觉。
wrist中的“果实离开夹爪”仍不等于“成功入篮”；后续仍须结合投放位置与前序携带证据，并保留未抓取/非入篮负例，禁止用单纯手空了加一。
2. 关键负样本被长停留样本稀释。
损失给正事件组0.4、困难HOLD组0.3，但困难组把入篮前后窗口与计到2后长时间运动混在一起取均值。
普通两次入篮专家：2个正帧、32个困难负帧，每个正帧权重是一个困难负帧的21.3倍。
seed7长停留：2个正帧、1003个困难负帧，其中事件附近只有32个；正帧/单负帧权重比668.7。
seed37长停留：2个正帧、2364个困难负帧，其中事件附近只有32个；权重比1576。
因此本想强化事件附近负例，实际却让这些负例在长轨迹里被摊薄；这是可确定的损失设计问题。它对最终性能的贡献需要同预算重训消融才能量化，当前不能把全部失败归因于它。
训练更久也没有自动解决泛化：step800训练记录的脉冲更尖、更准，但验证val_hold207第二次真实事件概率由step200约0.638降为0.0044，并仍有提前写入。只继续压低训练loss不是充分方案。

五、建议讨论的最小修复（本轮未实施）
保留原VLA、显式计数寄存器、防重锁、原场景、原结束规则及严格事件验收。
A. 把学习目标从“恰好这一帧发生ADD”改成“最近已确认入篮”：真实事件前始终负类；事件发生后0–4帧为正类。这与现有允许0–4帧写入的验收窗口一致，不提前平移物理标签，也不改变任务结束规则。重复帧增强应先给原始观测定标签再映射，不能复制出多个事件写入。寄存器仍每个携带/释放周期最多写一次。
B. 单独归一化每个事件附近的负例，尤其“仍夹着/已松开但尚未入篮”；长停留HOLD另成一组，避免随轨迹长度稀释。训练采样按事件周期平衡，保持全历史因果输入，不在事件处重置历史，不向模型输入GT或时间戳。
C. 独立分支追加已有wrist观测的低维特征，与front和状态共同判断；只改侧分支输入。前视用于携带前史，wrist补充局部释放证据。冻结VLA权重/输入/动作采样；在线提取与计数仍隔离执行，必须重新验证原实际前4步的数值和动作一致性。
不建议先改0.5阈值、放宽松开门、给计数取最大值、按完成次数封顶或硬编码释放后等3帧。

六、最小验证安排（待用户讨论后才执行）
复用当前11条训练记录；87继续作回归检查，232/1197继续保留测试。所有超参数/检查点只能由训练与验证集决定。
只比较两组等预算侧分支：A组使用修正的确认监督与事件平衡损失、仍只读front；B组完全同A，仅追加已有wrist。这可以判断补局部观测是否必要；原固定模型继续保留为基线。建议每组800步，4张A100；没有必要继续扩大采集。
预先锁定门槛：无入篮前写入、每次真实入篮0–4帧内恰好一次、没有抓到/风落/长停留不加计数、既有计数/决策窗口/配对门槛保持；目标计数不封顶，重复帧不重写。
先在训练/验证上逐帧通过，再看87回归。锁定配置后才对232/1197做一次保留测试；若失败原样报告，不用它们返调。随后才允许冻结VLA闭环，并重新核对实际执行前4步。
这套方案能否修复仍需实验验证；本轮没有把增加wrist或确认窗口当成已证实有效。

资源与完整性
本轮全程CPU诊断，原VLA未加载/未更新，四张A100占卡未停止。复核59个原文件与4个事件检查点均未变。未改变任何训练/推理/场景文件，仅新增诊断脚本与结果。
服务器诊断目录：{D}
'''
(D/'diagnosis_report.txt').write_text(report)
# Compact evidence figure. Diagnostic only; no test232/1197 information.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font=ROOT/'runs/harvestmem_v3_S2_count_memory_causal_20261116/NotoSansCJK-Regular.ttc';fontManager.addfont(str(font));plt.rcParams.update({'font.family':FontProperties(fname=str(font)).get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(13,8),layout='constrained');fig.suptitle('标签正确；事件识别与写入确认脱节（固定权重诊断，未训练）',fontsize=16)
for axes,name,event in [(ax[0,0],'test_reference87',165),(ax[0,1],'expert_214',157)]:
 e=next(x for x in native if x['name']==name and x['event']==event);tr=e['trace'];t=[x['t']-event for x in tr];axes.plot(t,[x['p_add'] for x in tr],label='ADD概率',color='#276aa8');axes.axhline(.5,ls='--',color='#888888',label='当前概率阈值');axes.axvline(0,color='black',ls=':',label='物理入篮');axes.axvspan(e['opening']-event,12,color='#60a884',alpha=.15,label='松开条件已满足');axes.set(title=('轨迹87：峰值提前7帧，入篮后太弱' if name=='test_reference87' else '验证214：上升沿越阈值，提前2帧写入'),xlabel='相对真实入篮帧',ylabel='概率',ylim=(0,1));axes.legend(fontsize=8,loc='upper right')
axes=ax[1,0];w=[next(x for x in loss if x['name']==n) for n in ['expert_0','train_hold7','train_hold37']];bars=axes.bar(['普通专家','seed7长停留','seed37长停留'],[x['positive_to_one_hard_negative_weight'] for x in w],color=['#96acb7','#c38148','#b9544e']);axes.bar_label(bars,fmt='%.1f',padding=4);axes.set(title='长停留稀释了关键负帧的惩罚',ylabel='每个正帧 / 每个关键负帧的损失权重',ylim=(0,1850))
axes=ax[1,1];ref=[e for e in native if e['name']=='test_reference87'];idx=np.arange(2);axes.bar(idx-.18,[e['peak_p'] for e in ref],width=.34,label='提前峰值',color='#c38148');axes.bar(idx+.18,[e['max_p_post0to4'] for e in ref],width=.34,label='入篮后0–4帧最大值',color='#276aa8');axes.axhline(.5,color='#888888',ls='--');axes.set(xticks=idx,xticklabels=['87第一次','87第二次'],ylim=(0,1),ylabel='ADD概率',title='仅放宽写入门不能补回两次事件');axes.legend()
fig.savefig(D/'diagnosis_evidence.png',dpi=150);plt.close(fig)
allresults={p.stem:json.loads(p.read_text()) for p in D.glob('*.json') if p.stem!='diagnostic_results'};(D/'diagnostic_results.json').write_text(json.dumps(allresults,indent=2))
with zipfile.ZipFile(D/'diagnostic_records.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in D.rglob('*'):
  if p.is_file() and p.suffix in ['.json','.py','.txt','.png','.log']:z.write(p,str(p.relative_to(D)))
with zipfile.ZipFile(D/'diagnostic_records.zip') as z:assert z.testzip() is None
print(json.dumps({'summary':summary,'audit':audit},indent=2))

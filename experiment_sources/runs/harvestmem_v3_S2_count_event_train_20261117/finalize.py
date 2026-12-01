"""Archive completed experiment without rerunning or tuning any model."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
from datetime import datetime,timezone
from settings import R,BASE,OLD

def read(name):return json.loads((R/(name+'.json')).read_text())
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(name,value):(R/(name+'.json')).write_text(json.dumps(value,indent=2,ensure_ascii=False))

def main():
 hashes=json.loads((OLD/'source_hashes_before_closed_loop.json').read_text());modified=[p for p,h in hashes.items() if sha(p)!=h]
 old_hash=json.loads((BASE/'experiment_results.json').read_text())['count_checkpoint_sha256']
 old_changed=[p for p,h in old_hash.items() if sha(BASE/'count_checkpoints'/p)!=h]
 processes=[]
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:argv=(proc/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
  except OSError:continue
  if '/workspace/gpu_occupy.py' in argv:processes.append({'pid':int(proc.name),'argv':argv})
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
 gpu_rows=[x.split(', ') for x in gpu.strip().splitlines()];app_rows=[x.split(', ') for x in apps.strip().splitlines()]
 occupied={x[0] for x in app_rows}
 audit={'checked_utc':datetime.now(timezone.utc).isoformat(),'protected_original_files_checked':len(hashes),'protected_original_files_modified':modified,'old_count_checkpoints_modified':old_changed,'occupier_processes':processes,'gpu_snapshot':gpu,'compute_apps_snapshot':apps,'all_four_gpus_occupied':len(gpu_rows)==4 and all(x[1] in occupied for x in gpu_rows),'actor_updates':0,'closed_loop_run_this_experiment':False,'adapter_connected':False,'original_actor_hash_from_four_feature_extraction_lanes':read('preflight')['actor_parameter_hash'],'l20_modified':False}
 assert not modified and not old_changed and processes and audit['all_four_gpus_occupied'],audit
 save('final_resource_audit',audit)
 checkpoint_hash={p.name:sha(p) for p in sorted((R/'checkpoints').glob('*.pt'))}
 save('checkpoint_sha256',checkpoint_hash)
 # Keep the full historical baseline and definitions that this experiment imports.
 dep=R/'baseline_reference';dep.mkdir(exist_ok=True)
 for parent,names in [(BASE,['experiment_results.json','count_training_protocol.json','side_count.py','closed_loop_validate.py']), (OLD,['source_hashes_before_closed_loop.json'])]:
  for name in names:
   p=parent/name
   if p.exists():(dep/name).write_bytes(p.read_bytes())
 for p in sorted((BASE/'count_checkpoints').glob('*.pt')):
  target=dep/p.name
  if not target.exists():target.write_bytes(p.read_bytes())
 all_json={p.stem:json.loads(p.read_text()) for p in sorted(R.glob('*.json')) if p.name!='experiment_results.json'}
 all_json.update(remote_run=str(R),limitations=[
  'Offline gate failed; no new closed loop, actual first-four-action parity, or decision-adapter trial was run.',
  '800 optimizer updates completed; step200 threshold0.5 was selected using validation only. No candidate passed all validation gates.',
  'Persistent counts use an explicit event-written register; this is not evidence that recurrent hidden states learned permanent counting.',
  'Real removal examples are absent. Signed arithmetic tests do not establish visual removal recognition.',
  '232 and 1197 were excluded from training/selection but are previously inspected diagnostic tests, not pristine new blind layouts.',
  'Baseline uses the previous fixed checkpoint. Data and architecture changed together; this does not isolate their causal contributions.',
  'Dense visual feature and raw image caches remain at manifest source paths on the server; the downloadable archive contains all predictions, checkpoints, scripts, logs, labels and metadata, not those multi-GB caches.',
  'Conditional online scripts were prepared and statically checked but not exercised, because the offline prerequisite failed.'
 ])
 save('experiment_results',all_json)
 selected=read('selected_event');curve=read('training_curves');rows=[x for x in read('comparison_summary')['rows'] if x['variant']==0]
 pairs=read('event_test')['pair_rows'];old_pairs=read('baseline_test')['pair_rows']
 correct=lambda a:sum(x['prediction']==x['count'] for x in a)
 report='''Count 事件识别与独立计数保持：本轮训练和离线结果
日期：2026-11-17

结论
已按授权完成 4 张 A100、800 次优化更新。离线验收失败，按照“离线通过后再闭环”的要求，本轮未启动闭环，也未接入决策适配器。
原 VLA 未训练、场景和结束规则未修改、未大规模采集。已恢复四卡占用。

数据与训练
复用原数据，并回放 seed7、seed37 的已有失败动作记录；另恢复已有 seed207 验证记录和 seed1007 测试记录。共 21 条历史轨迹、18614 帧；训练 11 条、9719 帧、19 次真实入篮事件。
布局 232 和所有 1197 记录只用于测试。训练仍只有已有三个专家布局与既有失败记录，没有新增任务采集。
四卡 DDP，全局每步 8 条完整因果历史；仅训练 298275 参数的事件分支。事件输入为冻结视觉特征、当前关节/夹爪状态及因果差分，不含真值计数、时间进度、任务阶段或失败动作标签。
事件输出 HOLD/ADD/REMOVE；独立整数寄存器只在获准的事件写入时变化。保持是显式状态机制，不应表述成 GRU 学会了永久保存计数。

标签与防重复写入核验
按物理入篮状态独立重算标签，21 条轨迹无标签差异。重复静止帧后重新计算事件增量，避免将一个事件复制成多次监督。
防重逻辑：夹爪闭合边沿允许一个候选；只有学到的 ADD 信号和松开条件共同成立才写入。夹爪动作本身不会加一；写入后消耗许可，下一次闭合前不再重复写。
预检曾发现 q<=0.025m 的闭合阈值排除了夹着果实的正常轨迹；在训练前仅用训练集修正为 q<=0.03m，松开条件 q>=0.035m。19 个训练入篮事件均可满足。修正前的失败审计也已留存。
正确事件脉冲的逐帧回放、同一正信号重复 100 次只写一次、重置、超过目标 2 后可到 3、移除算术 3->2、四帧分块与全历史一致性均通过。以上是工程机制检查，不代表学习到的事件识别已通过。
本数据没有真实出篮样本，REMOVE 的视觉识别能力未获验证；没有用运行最大值或计数封顶来掩盖错误。

模型选择
训练实际完成 800 步；保存 100/200/400/800 全部检查点。事先规定仅用验证集选择检查点及 0.5/0.7/0.9 置信阈值，测试集未参与选择。
最终用于测试的是第 200 步、阈值 0.5。没有任何候选通过全部验证门槛：该候选的计数/决策窗口准确率通过，但存在提前写入；400/800 步在验证失败记录上还会漏事件。没有因为训练 loss 下降而将第 800 步直接当作更好的模型。

同轨迹、同查询位置的离线对照
下列旧模型为上一轮独立总数分类分支的固定第 800 步；新模型为本轮验证集选择的候选。比例是计数读数准确率，不是闭环任务成功率。
'''
 labels={'expert_221':'专家布局221','expert_232':'专家布局232','test_failed1197':'未抓取1197','test_early1007':'提前停1007','test_overpick1197':'超采1197','test_reference87':'原VLA成功轨迹87','test_hold1007':'长停留1007'}
 for x in rows:report+=f"{labels[x['name']]}：旧 {x['old_query_accuracy']:.1%} -> 新 {x['new_query_accuracy']:.1%}；决策窗口 {x['old_ready_accuracy']:.1%} -> {x['new_ready_accuracy']:.1%}。\n"
 report+=f'''同当前观测、不同历史的配对检查：旧 {correct(old_pairs)}/{len(old_pairs)} -> 新 {correct(pairs)}/{len(pairs)}。测试包含原始历史和两组静止帧重复历史。
超采1197原来的计数2->1在本轮回放中消失；测试各历史版本均无无因回退。232现在能读出1和2，不能再归为始终报0的问题。

为什么仍判定失败
1. 原成功轨迹87：两个真实入篮分别在165/305帧，新分支均未写入，全程报0。这是计数识别退化；本轮没有重新执行VLA，所以不能称为机械抓取退化。
   第一处 ADD 峰值约0.652在158帧，当时夹爪约0.02866m，尚未松开，写入门正确阻止；真正松开/入篮后没有达到条件的信号。第二处峰值约0.397，也偏早且低于0.5。当前证据指向事件识别的时序和强度不足，而不是正确计数写进去后被遗忘。
2. 原始测试历史11次真实事件，共产生9次写入：其中8次提前1–3帧，1次准时，另2次漏掉。严格验收要求在物理事件发生后0–4帧内且仅写一次，不能用整体计数准确率掩盖提前写入。
   232写入168/314，真实169/315；超采1197写入187/376，真实190/378。静止重复历史也保留了这些问题。
3. 因果四帧分块与128帧分块、CPU与GPU的计数/写入序列一致；最大概率差约9.54e-7。缓存特征上的链路检查通过，不等同于本轮已验证真实在线执行的前4步。

当前证据与下一步边界
这轮证明：独立事件寄存器可以避免已有长停留轨迹上的无因回退，部分原先失败布局的历史区分也明显改善。但学到的事件识别仍不能可靠覆盖原成功轨迹，且写入时刻不够准确，因此还不能宣称“记忆已可靠负责决策”或“完整闭环跑通”。
不能根据这些结果证明增加seed7/37与换架构各自贡献多少，本轮是组合修复对照；232/1197虽然未参加训练与选择，但此前已做过诊断，不是全新的盲测。
后续需要先解决入篮附近的时序识别与确认；不建议放松夹爪门或接受提前写入来换取通过。本轮没有追加训练、修改门槛或用测试轨迹调参。

留存与资源
新四个检查点、旧四个对照检查点、全部评估预测/静止重复结果/成对结果、训练曲线、标签审计、失败预检、日志和脚本均已归档。大体积原始图像和冻结特征缓存保留在服务器，归档提供路径及哈希。
59个受保护原文件和旧计数检查点复核未变。四卡占用已恢复；未动L20。
服务器运行目录：'''+str(R)+'\n'
 (R/'training_report.txt').write_text(report)
 make_plot(labels)
 deliver=R/'deliverables';deliver.mkdir(exist_ok=True)
 with zipfile.ZipFile(deliver/'complete_records.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(R.rglob('*')):
   if not p.is_file():continue
   rel=p.relative_to(R)
   if 'deliverables' in rel.parts or '__pycache__' in rel.parts or p.suffix=='.pyc':continue
   if rel.parts[0]=='data':continue
   z.write(p,str(rel))
  # Explicitly walk each episode once, resolving old read-only directory links.
  for ep in read('dataset_manifest'):
   for p in sorted((R/'data'/ep['name']).iterdir()):
    if p.is_file() and p.name not in ['features.npy','raw.npz']:
     z.write(p,str(Path('data')/ep['name']/p.name))
  z.writestr('CACHE_LOCATIONS.txt','Full raw images / frozen features remain on the server. See dataset_manifest.json for source paths and feature hashes. No new trajectories were collected.\n')
 with zipfile.ZipFile(deliver/'complete_records.zip') as z:assert z.testzip() is None
 print(json.dumps({'archive_bytes':(deliver/'complete_records.zip').stat().st_size,'resource_audit':audit},ensure_ascii=False))

def make_plot(labels):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties,fontManager
 font=R.parent/'harvestmem_v3_S2_count_memory_causal_20261116/NotoSansCJK-Regular.ttc'
 if font.exists():
  fontManager.addfont(str(font));plt.rcParams['font.family']=FontProperties(fname=str(font)).get_name()
 plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(3,2,figsize=(14,12),layout='constrained')
 fig.suptitle('事件识别与独立计数保持：完成800步，离线未通过\n测试候选：验证集选择step200 / 阈值0.5；本轮未启动闭环',fontsize=17)
 curve=read('training_curves');ax=axes[0,0];ax.plot([x['step'] for x in curve],[x['loss'] for x in curve],color='#2667a8');ax.axvline(200,color='#bc5f23',ls='--',label='验证选择200步');ax.set(title='事件分支训练损失',xlabel='优化步',ylabel='加权交叉熵');ax.legend()
 rows=[x for x in read('comparison_summary')['rows'] if x['variant']==0];ax=axes[0,1];positions=list(range(len(rows)));ax.barh([x-.18 for x in positions],[x['old_query_accuracy']*100 for x in rows],height=.34,color='#9aa7b0',label='旧独立计数');ax.barh([x+.18 for x in positions],[x['new_query_accuracy']*100 for x in rows],height=.34,color='#2667a8',label='新事件+寄存器');ax.set_yticks(positions,[labels[x['name']] for x in rows]);ax.set(xlim=(0,106),xlabel='计数查询准确率 (%)',title='离线同轨迹对照；非任务成功率');ax.invert_yaxis();ax.legend(fontsize=9,loc='lower left')
 for ax,name in zip([axes[1,0],axes[1,1],axes[2,0]],['expert_232','test_overpick1197','test_reference87']):
  p=json.loads((R/f'predictions/{name}_v0.json').read_text());b=json.loads((R/f'baseline_predictions/{name}_v0.json').read_text());t=list(range(len(p['true_counts'])))
  ax.step(t,p['true_counts'],where='post',color='#20252b',lw=3,alpha=.4,label='物理真值');ax.step(t,b['predictions'],where='post',color='#9aa7b0',ls='--',lw=1.8,label='旧计数');ax.step(t,p['predictions'],where='post',color='#2667a8',lw=1.6,label='新计数');ax.set(title=labels[name]+'：逐帧计数',xlabel='原始帧',ylabel='篮内数量',yticks=[0,1,2],ylim=(-.1,2.2));ax.legend(loc='upper left',fontsize=9)
 ax=axes[2,1];d=[x for x in read('failure_timing_diagnosis') if x['name']=='test_reference87' and x['true_event_t']==165][0];win=d['window'];t=[x['t'] for x in win];ax.plot(t,[x['event_probability'] for x in win],color='#2667a8',label='ADD概率');ax.axhline(.5,color='#9aa7b0',ls='--',label='写入概率阈值');ax.axvline(165,color='#20252b',ls=':',label='真实入篮');eligible=[x['t'] for x in win if x['gripper']>=.035]
 if eligible:ax.axvspan(min(eligible),max(t),alpha=.13,color='#2a976e',label='夹爪已松开区间')
 ax.set(title='成功轨迹87：信号过早，松开后不足',xlabel='原始帧',ylabel='事件概率',ylim=(0,1));ax.legend(fontsize=9)
 fig.savefig(R/'results_overview.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()

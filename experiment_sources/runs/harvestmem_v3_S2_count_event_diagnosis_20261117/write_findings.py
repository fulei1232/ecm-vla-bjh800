import json,hashlib,subprocess,zipfile
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent/'harvestmem_v3_S2_count_isolated_20261117';OLD=R.parent/'harvestmem_v3_S2_count_semantic_20261116'
x=json.loads((D/'diagnosis.json').read_text());coverage=x['coverage'];train=[v for v in coverage if v['split']=='train'];avail=json.loads((D/'available_failure_coverage.json').read_text());moving=[v for v in avail if v['count2_moving_frames']]
protected=json.loads((OLD/'source_hashes_before_closed_loop.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
prior=json.loads((R/'experiment_results.json').read_text());weights={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'count_checkpoints').glob('*.pt')};assert weights==prior['count_checkpoint_sha256']
occ=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  if b'/workspace/gpu_occupy.py' in p.read_bytes().split(b'\0'):occ.append(int(p.parent.name))
 except OSError:pass
assert occ==[1495059],occ
resource={'optimizer_updates':0,'actor_loaded':False,'count_checkpoint_files_unchanged':weights,'protected_original_files_unchanged':len(protected),'occupier_container_pids':occ,'gpu_snapshot':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True)}
(D/'resource_and_integrity.json').write_text(json.dumps(resource,indent=2))
protocol={
 'status':'PROPOSAL_ONLY_NOT_EXECUTED',
 'actor':'Frozen original stable checkpoint399, original memory inputs, absolute time, normalization, chunk4 and EMA0.5; independent CPU process for online counter.',
 'minimum_change':'Keep frozen vision and small event GRU scale. Replace per-frame total-count classification with supervised event-write/hold head and a separately stored count state. Only observed recognized count-change events can update the state; ordinary motion or rest cannot overwrite it.',
 'input':'Existing frozen front-image features and their causal differences, observed joint/gripper states/differences, full causal history. No oracle phase, basket count, success flag, absolute clock or future frames.',
 'supervision':'Delta count from independently verified physical occupancy labels. Keep original transition timestamps; do not move labels earlier. Recompute deltas AFTER stationary-frame repetition so one event is supervised once. Include long grasp/transport evidence (existing own-detach to entry range67-97frames).',
 'data':'Retain previous3traininglayouts and training records; add only previously unused existing control/density seed7 and37 for count2-with-motion. Keep previous test232 and count_aux/density1197 out of training. Candidate new hold validation: frozen/density207; additional held-out motion: control/density1007. All failed actions excluded from imitation.',
 'physical_semantics':'Environment is current physical occupancy, not definitionally monotonic. No running-max wrapper or saturation at target2. Update mechanism must distinguish real changes from hold, preserve uncertainty for unsupported events. Existing53audited trajectories contain no count-decrease event, so removal/out-of-basket detection cannot be claimed trained or validated.',
 'budget':'Discuss before execution. Suggested first candidate800updates on4A100 with checkpoints100/200/400/800; existing step800 model is frozen baseline. No VLA or adapter training.',
 'gates':'Keep previous original count and execution metrics. Add event miss/double-count/false-count and latency reports, unchanged-count motion holds, repeated-observation no-add, same-current paired histories, full-stream vschunk4/reset parity. Event latency is reported separately and does not override decision-window correctness. No adapter until count gates and original execution regression pass.',
 'controls':'Do not claim this combined data+event/hold repair isolates a single training cause. If paper attribution is required, a same-data/same-budget count-CE control is an additional experiment requiring discussion.',
 'holdout_limit':'Existing successful N2 dev corpus has only214,221,232, all already inspected.232 remains a regression case, not freshblindtest. Other existing N>=3 demonstration prefixes could provide additional offline count checks, explicitly not new N2 closed-loop results.'}
(D/'proposed_minimal_repair.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
lines=[
'独立计数分支：事件识别与计数保持诊断｜2026-11-17',
'',
'本轮只诊断，没有训练，没有改变VLA、场景、结束规则或数据集。所有模型探针在CPU上用固定800步计数检查点执行，原VLA未载入，四张A100原占卡进程一直保留。',
'',
'最重要的结论',
'两种失败共享一个机制：现有分支不是“检测事件，然后保存计数”，而是每帧把视觉和关节历史送入GRU，再重新分类0/1/2。GRU隐状态和总数读出没有单独的写入/保持边界；新的视觉内容可以把原本正确的计数读出覆盖。代码没有在异常时刻reset或截断历史。本轮完整序列重算与原缓存预测类别逐帧一致，最大概率差小于5e-6，排除了这两例是在线历史接口或数值设置新出错的解释。',
'',
'新布局232为什么一直报0',
'该轨迹实际在169和315帧分别入篮；363帧的读数始终为0，两个回位边界的p(0)约0.99984。原始图像、标签和归一化状态已核验，没有发现图像空白、非有限特征或错标签。',
'本轮将布局221回位时正确读出1或2的隐藏状态接到布局232：继续喂232原来的后续观察，或只是重复232同一张回位画面，均在第3个新观察后回到0；读出2时经过2→1→0。相同隐藏状态继续看221自己的回位画面，32帧中仍保持原来的1或2。',
'这说明即使人为提供了具有正确读数的历史状态，232的视觉内容也不能让它稳定保持。因此不能把问题仅描述为“入篮瞬间没检测到”，也不能认为增加一个事件分类标签但保留原来每帧总数重分类，就一定会解决。',
'此前完整视觉序列/关节状态交换也一致：232视觉+221关节仍报0；221视觉+232关节能报1/2。进一步只替换4×4视觉特征的一行，或补偿初始静态特征偏移，都未修好232。证据指向布局相关视觉表征与读出耦合，不支持已定位到某一块背景、单个patch损坏或简单归一化错误。',
'隐藏状态移植和特征交换属于非自然输入干预，只定位固定模型的敏感性，不能单独证明某个训练因素占全部因果责任，也不能证明原始视觉信息完全不存在。',
'',
'计到2为什么又回到1',
'超采1197记录在378帧实际达到2，模型已在374帧提前读出2；422帧读数退回1，实际两颗一直留在篮中。此前已放入的两颗没有掉出，也没有新的合法计数减少事件。',
'固定410帧正确读出2的同一隐藏状态，分别继续输入剩余71帧：',
'原视觉+原关节：第12个后续观察（422帧）退回1，余下60帧为1。',
'冻结410帧视觉、关节继续变化：71帧全部保持2。',
'视觉继续变化、冻结410帧关节：仍在422帧退回1。',
'视觉与关节均冻结：71帧全部保持2。',
'因此这次退回并非单纯“时间久了遗忘”，也不是关节输入的直接变化触发；后续视觉内容足以覆盖当前读数。状态没有被程序重置。',
'',
'数据为什么允许这种错误解',
f'训练实际只有{sum(v["frames"] for v in train)}帧、{sum(v["events_up"] for v in train)}次真实入篮事件；800步优化并不等于看到800个独立事件。',
f'所有训练中计数为2的{sum(v["per_count"]["2"]["frames"] for v in train)}帧都位于休息位附近：关节与休息位最大偏差最高约0.081rad，超过0.2rad的帧数为0。少量DART残余关节运动不等于见过计到2之后重新接近果实。',
'相比之下，计数为1时包含大量再次接近/抓取/搬运。数据使“2≈回位结束、1≈再次运动”成为一个可以取得低训练损失的捷径；固定视觉/状态对照与这一解释一致。它是明确的数据覆盖缺口和可信机制解释，不是已做训练消融后确认的唯一原因。',
'现有loss已经做了每条轨迹内部的计数类别均衡和轨迹均衡，不能简单把它归咎于0帧数量多。类别均衡并没有消除“计数与动作阶段绑定”的缺口；静止重复增强也无法创造计到2后运动的样本。',
'两次真实闭环决策窗口误判也定位了：seed7与37都在162帧实际首次入篮时仍读0，到下一次查询已读1。它们是事件更新延迟，与232整回合为0、超采后从2退1应分开统计。原始95%等指标保留，不用统一平均数掩盖。',
'',
'不用新采集，现有记录就有补充材料',
f'检查旧36条策略闭环记录，已有{len(moving)}条含“篮中为2但明显离开休息位”的记录，共{sum(v["count2_moving_frames"] for v in moving)}帧。',
'建议仅新增读取既有 control/density seed7和seed37进入下一轮训练候选：分别971和2332帧这类状态。它们仍属于原训练主布局。继续保留本轮失败的count_aux/density1197、测试布局232，不回灌训练。可另留frozen/density207作保持验证，control/density1007作额外保持测试。',
'这些记录只提供视觉/状态历史与计数监督，错误动作不作为任何模仿学习目标。需要的只是从旧动作记录恢复观察和冻结视觉特征，不需要采集新轨迹。',
'',
'建议讨论的最小修复',
'1. 原VLA、视觉主干、绝对时间记忆、归一化和前4步执行链路全部保持冻结，继续采用独立CPU进程读数。保留现有800步分支作为固定对照。',
'2. 在小分支内部把“总数每帧重猜”改成“事件识别→受控写入→独立保存计数”。学习器负责判断观察到的计数变化事件；没有新事件时，计数状态保持，不允许普通运动或当前画面直接重写它。保持是结构机制，不应包装成GRU自行学会了永久记忆。',
'3. 事件识别先复用已有冻结前视特征、因果特征变化、关节/夹爪状态，不同时改视觉主干或VLA。第一次、第二次有效入篮共享同一种新增事件标签；风落、空抓、只搬运未入篮、重复看到同一次放果、入篮后继续运动都作为明确的无新增事件样本。不能只以开夹或回位作为入篮证据。',
'4. 标签从已核验的物理计数差分生成；发生改变的时刻不前移。静止观察增强后重新计算差分，不能复制正事件标签导致同一次入篮加好几次。已有训练中自身摘下到入篮间隔67—97帧，训练必须保留完整抓取/运输前因，不能只截取入篮前后几帧。按事件、困难负例和保持段均衡监督。',
'5. 必须防重复写入：同一次入篮的连续高分/重复观察只能算一次，下一次写入需要新的事件证据。不得把计数封顶在目标2；否则会掩盖超采。真值计数只作为离线标签，绝不进入线上识别器或直接触发停止。',
'',
'不能用历史最大值简单修补',
'环境task_v2_env.py的in_basket()按果实当前物理位置计算，并非定义上永不减少的累计数量。现有17条计数轨迹和额外36条旧闭环中未出现计数下降；这是53条记录的统计，不是环境保证。直接对旧读数做running-max，会锁死旧模型374帧提前计到2等误报，也没有修复232漏计。',
'因此方案需要明确“计数变化事件才更新”，保留真实出篮/移除或不确定事件的处理边界；不能宣称尚无训练数据的出篮识别已经解决。第一轮只验证已有不掉出案例中，普通移动不会无故降低计数；环境真实结束规则始终原样。',
'',
'训练和验收提案（尚未执行）',
'建议先只训练一组小分支，仍用4张A100、800步，沿用100/200/400/800检查点和验证集选点，原800步分支为固定对照。预算需在讨论后执行；本轮没有优化器更新。若论文需要分清补数据与新结构的贡献，再追加同数据同预算的原总数CE对照，不能把一次组合修复冒充单项消融。',
'在原逐帧/查询/决策窗口指标之外，单列真实事件漏检、误加、重复加、更新时间、无事件运动期间回退。计数延迟单独报告，不能用延迟容忍替代决策窗口必须正确的要求。',
'验收至少包括232新布局、1197超采后续、2801帧未抓取保持0、1和2的同当前观察不同历史、重复静止观察不重复计数，以及完整历史与逐4帧运行一致。离线计数过关后，才做原单布局6种子旁路闭环和实际前4步/命令回归；这些都过关后才讨论接适配器。',
'现有开发示范目录53个attempt中，成功N=2布局只有214/221/232，且都已经看过；后续232是回归集，不是新盲测。可从既有N≥3示范中预先留出前两次入篮的前缀，仅作额外离线计数检查，不能冒充改变N后的闭环成功或新的N=2场景结果。当前无需为了这个限制立即扩大采集。',
'',
'本轮边界与资源',
'结论已足够支持优先修复“写入/保持没有隔离”和“2后运动覆盖为空”。新布局事件识别能否由这一最小改动修好仍需训练与留出验证，不能提前保证成功。未做新的训练因果消融、未接适配器、未做新布局闭环。',
'四张A100占卡进程持续为容器PID1495059，原VLA代码/配置59项及4个计数检查点哈希均未改变。',
'远端诊断目录：'+str(D),
]
(D/'report.txt').write_text('\n'.join(lines)+'\n')
combined={'diagnosis':x,'available_failure_coverage':avail,'event_temporal_coverage':json.loads((D/'event_temporal_coverage.json').read_text()),'existing_dev_inventory':json.loads((D/'existing_dev_inventory.json').read_text()),'proposal_not_executed':protocol,'resource_and_integrity':resource}
(D/'evidence.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2));print('report_and_evidence_ready')

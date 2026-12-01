from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
ROOT=Path('/media/fulei/fuleivla/ecm_vla');RUNS=ROOT/'runs';D=RUNS/'experiment_records_index_20261117';V=ROOT.parent/'acm_vla/vendor/robomme_policy_learning'
D.mkdir(exist_ok=True)
rows=[]
for p in sorted(RUNS.glob('harvestmem_v3_S2*')):
 if not p.is_dir():continue
 files=[str(x.relative_to(p)) for x in sorted(p.iterdir()) if x.is_file() and x.suffix in ['.json','.txt','.md','.log','.py','.zip','.patch']]
 dirs=[x.name for x in sorted(p.iterdir()) if x.is_dir()]
 rows.append({'run':p.name,'path':str(p),'top_level_record_files':files,'directories':dirs})
source=[]
relative=['src/memory_management/event_keyframes.py','src/memory_management/policy_adapter.py','src/memory_management/config.py','src/memory_management/candidate_generation.py','src/memory_management/event_detection.py','src/memory_management/bounded_bank.py','src/memory_management/online_controller.py','src/memory_management/packer.py','src/memory_management/action_representation.py']
for base,paths,label in [(ROOT,relative,'ecm_vla'),(V,['src/mme_vla_suite/models/config/robomme/perceptual-framesamp-modul.yaml','src/mme_vla_suite/models/integration/history_pi0.py','src/mme_vla_suite/models/integration/history_gemma.py','src/mme_vla_suite/models/representation/mem_encoder.py','src/mme_vla_suite/models/representation/percep_mem.py','src/mme_vla_suite/policies/policy.py','src/mme_vla_suite/policies/policy_config.py'],'vendor')]:
 for rel in paths:
  p=base/rel;assert p.is_file(),p;b=p.read_bytes();dst=D/'source_snapshot'/label/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b)
  source.append({'original':str(p),'snapshot':str(dst.relative_to(D)),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)})
patches=[{'file':str(p.relative_to(D)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted((D/'patches').glob('*.patch'))]
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'root':str(ROOT),'runs':rows,'current_source_snapshot':source,'patches':patches,'git_commit_coverage':'not_audited; .git exists but git executable is unavailable in this server shell','index_only_no_new_training':True}
(D/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
priority=[
('最新：事件87漏记/提前写入根因（仅诊断）','harvestmem_v3_S2_count_event_rootcause_20261117',['diagnosis_report.txt','diagnostic_results.json','label_alignment.json','geometry_audit.json','event_timing.json','loss_weight_audit.json','writer_isolation.json','protocol.json','resource_and_integrity_audit.json','diagnostic_records.zip']),
('事件识别+独立保持，4A100训练800步，离线失败、未闭环','harvestmem_v3_S2_count_event_train_20261117',['training_report.txt','experiment_results.json','event_protocol.json','dataset_manifest.json','label_and_writer_audit.json','training_curves.json','validation.json','selected_event.json','event_test.json','baseline_test.json','offline_gate.json','closed_not_run.json','final_resource_audit.json','logs/train_event.log','checkpoints/step100.pt','checkpoints/step200.pt','checkpoints/step400.pt','checkpoints/step800.pt','deliverables/complete_records.zip']),
('独立分类计数分支失败原因与事件保持提案','harvestmem_v3_S2_count_event_diagnosis_20261117',['report.txt','evidence.json','diagnosis.json','proposed_minimal_repair.json','diagnosis_records.zip']),
('独立分类计数+冻结VLA；包含原执行闭环回归','harvestmem_v3_S2_count_isolated_20261117',['report.txt','experiment_results.json','count_training_protocol.json','count_offline_gate.json','first4_parity.json','closed_loop_results.json','executed_command_audit.json','count_stage_gate.json','isolated_count_records.zip']),
('计数辅助监督失败归因：共享执行/顺序编码/历史增强','harvestmem_v3_S2_count_failure_diagnosis_20261117',['diagnosis_report_zh.txt','diagnosis_results.json','gradient_decomposition.json','diagnosis_records.zip']),
('两组400步共享计数辅助实验；36次闭环','harvestmem_v3_S2_count_semantic_20261116',['experiment_report_zh.txt','ARCHIVE_README.txt','experiment_results.json','protocol.json','training_curves.json','offline_gate.json','closed_loop_results.json','closed_loop_failure_analysis.json','source_hashes_before_closed_loop.json','experiment_records.zip']),
('完整/清空/替换历史与时间捷径对照','harvestmem_v3_S2_count_memory_causal_20261116',['Count计数记忆对照报告_20261116.txt','summary.json','audit_results.json','matched_probe_corrected.json','clock_metrics.json']),
('稳定执行设置与实际前4步回归','harvestmem_v3_S2_count_stable_v2_20261116',['final_metrics.json','verify_summary.json','verify_execution_audit.json','resource_final.json']),
('稳定actor来源：绝对关节目标训练','harvestmem_v3_S2_count_absolute_20261116',['spec.json','final_metrics.json','contract_regression.json','serving_contract_regression.json']),
('状态输入及范围修复','harvestmem_v3_S2_count_state_20261116',['state_contract_inspection.json','state_quantization_audit.json','state_range_change.json','final_metrics.json']),
('单布局全阶段拟合','harvestmem_v3_S2_count_single_balanced_20261116',['spec.json','label_audit.json','validation_summary.json','summary.json']),
('诊断脚本修复/少布局拟合','harvestmem_v3_S2_diagnostic_fit_20261116',['spec.json','live_input_alignment.json','summary.json'])]
lines=['ECM_VLA 实验记录读取索引（2026-11-17）',f'服务器：bja100-4\n项目根目录：{ROOT}',
'先看本目录 FRAMEWORK_STATUS.txt，了解哪些模块启用、哪些只是历史分支或未执行提案。',
'记录组织：主要按run目录保留脚本、配置、日志、JSON结果、检查点、视频/逐帧记录和完整归档，并辅以哈希、补丁；未核实每项修改是否都有对应Git提交。不能将本索引解释成逐提交的完整版本历史。',
'阅读顺序：先TXT报告，再experiment_results/diagnostic_results JSON，再具体审计和逐帧预测。权威实验状态以offline_gate、closed_not_run、各stage state为准；completed=true可能只代表作业执行结束，不表示科学验收通过。',
'重要边界：新事件训练完成800步，但验证选中step200；没有候选通过完整离线门槛，因此本轮无新闭环。此前count_isolated的6/6不能写成新事件分支已通过6/6。']
for title,name,files in priority:
 lines.extend(['',title,str(RUNS/name)])
 for fn in files:
  p=RUNS/name/fn;assert p.is_file(),p
  lines.append('  '+fn)
lines+=['','逐帧记录怎么读',
'事件训练：predictions/ 为新事件模型测试预测；baseline_predictions/ 为旧计数模型对照。baseline_reference/ 有旧检查点与结果。pretrain_writer_threshold_rejected/ 保留训练前被否决的阈值方案。',
'最新诊断：predictions/ 只有训练/验证与指定87，不含232/1197；event_timing.json含逐帧概率、夹爪、写入状态、物理真值。',
'闭环记录：已有闭环实验的 closed_loop/.../seed*/ 中保存 result.json、trace.jsonl、filter_trace.jsonl、视频和日志（具体文件以目录清单为准）。最新事件训练/根因诊断没有新闭环目录，这是有意的门槛控制。',
'数据缓存：count_isolated/data/、count_event_train/data/ 保留features.npy、raw.npz、states/counts等；部分是复用旧缓存的目录软链接。dataset_manifest.json给出来源与特征哈希。不要只复制目录软链接后就认为带走了完整数据。',
'归档zip通常排除大体积图像和特征缓存，但保留路径/哈希；完整缓存仍在服务器。',
'','修改记录与源码',
'patches/：从本地交付件补充到服务器的4份历史修复补丁。它们互有阶段重叠，不要按顺序盲目重复apply。',
'source_snapshot/：本次整理时的16份关键源码/配置快照；manifest.json记录原始绝对路径与SHA256。过去实验版本应优先看对应run的脚本、source_hashes、失败尝试目录和补丁。',
'新事件实现位于 count_event_train/event_model.py、train_event.py、audit_labels.py、evaluate_event.py、install_event_reader.py。最新根因诊断实现位于 count_event_rootcause/diagnose.py、visual_audit.py。',
'稳定actor检查点：'+str(RUNS/'harvestmem_v3_S2_count_absolute_20261116/ckpt/mme_vla_suite/k0_count_absolute/399'),
'检查点父目录有history_config.txt、memory_sampling.json、model_input_config.json、action_representation.json、execution_config.json、action_sampling.json。',
'','全部S2目录（供追溯早期中间尝试；各目录细目见manifest.json）']
lines += ['  '+x['path'] for x in rows]
lines+=['','只读查看命令示例：',f'cd {ROOT}',f'cat {D}/FRAMEWORK_STATUS.txt',f'less {D}/INDEX.txt',f'python3 -m json.tool {RUNS}/harvestmem_v3_S2_count_event_train_20261117/offline_gate.json',f'tail -n 40 {RUNS}/harvestmem_v3_S2_count_event_train_20261117/logs/train_event.log']
(D/'INDEX.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps({'index':str(D/'INDEX.txt'),'runs':len(rows),'source_snapshots':len(source),'patches':len(patches),'all_priority_files_verified':True},ensure_ascii=False))

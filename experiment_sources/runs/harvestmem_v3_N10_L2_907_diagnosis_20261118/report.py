import json
from pathlib import Path
p=Path(__file__).resolve().parent;d=json.loads((p/'raw/result.json').read_text());s=d['summary'];rest=d['protocol']['rest']
def steps(case,arm):
    f='capture.json' if arm=='archived' else 'branches.json'
    data=json.loads((p/'raw'/case/f).read_text())
    return data['archived']['steps'] if arm=='archived' else data['branches'][arm]['steps']
lines=['N=10 冻结 L2 的 907 回退诊断　2026-11-18','',
'两组检查点均已固定并校验 SHA256。本轮没有训练或改变配额，也没有进行留出集测试。诊断分支的专家与混合动作不计作模型验收。',
'907/7 的直接原因是首窗第1关节回位不足并再次向外运动，第16步位置误差超过0.05。907/37 的直接原因是第32步查询生成的动作块持续给第5关节向外的目标，第38步位置越界。相同状态的关节替换与专家接手验证了这两项局部机制。更深层的训练原因支持覆盖缺口和监督取舍，但尚未用独立配额消融区分“撤掉旧纠偏”和“加入新边缘样本”的各自贡献。','',
'907 / 种子7，首窗逐步证据。全部位置和动作目标均减去休息位，单位rad。',
'步 | 归档补样行动前J1 | 归档补样目标 | 归档对照目标 | 同状态专家一步目标 | 补样执行后J1 | 补样保持']
arch=steps('edge_907_7_0','archived');control=steps('edge_907_7_0','exact_control')
for i in (0,3,7,11,14,15):
    a=arch[i];b=control[i]
    vals=[a['pre']['q'][0]-rest[0],a['raw'][0]-rest[0],b['raw'][0]-rest[0],a['expert_same_state'][0]-rest[0],a['post']['q'][0]-rest[0]]
    lines.append(f"{a['t']} | "+' | '.join(f'{v:+.6f}' for v in vals)+f" | {a['post']['finish_streak']}")
lines+=['',
'两组归档首窗命令来自完全相同锚点、原始缓存观测和噪声。命令在查询时生成并连续执行16步，未逐步重新查询模型；上表专家一步标签则在每个归档补样模型行动前的真实状态重新计算。',
'首窗停止条件沿用原协议：末端向休息位接近至少0.5mm，或所有关节已在0.05rad内且末端离开距离小于20mm；继续还须离开至少20mm并朝向候选目标。补样组第16步J1误差+0.050632rad，末端相对休息位增加10.7689mm，故判不确定。最终仍能在第109步达到原生40步，但严格首窗项失分。','',
'同一首窗锚点的归档动作互换，只换J1。',
'分支 | 第16步J1误差 | 首窗判定 | 末端离开变化(mm)']
for arm,label in [('exact_edge','补样原动作'),('exact_control','对照原动作'),('exact_edge_joint_control','补样，仅J1改对照'),('exact_control_joint_edge','对照，仅J1改补样')]:
    r=s['edge_907_7_0']['branches'][arm];m=r['first_window']
    lines.append(f"{label} | {r['last_error'][0]:+.6f} | {m['signal']} | {m['away_m']*1000:+.4f}")
lines+=['','907 / 种子37，第33–38步的同状态动作比较。位置和目标单位rad。',
'步 | 归档行动前J5 | 归档补样目标 | 重算补样目标 | 同输入重算对照目标 | 同状态温和专家一步目标 | 归档执行后J5 | 实测速度 | 保持']
for a in d['stepwise']['edge_907_37_32'][:6]:
    values=[a['shared_q_error'][4],a['archived_target_error'][4],a['edge_recomputed_target_error'][4],a['control_recomputed_target_error'][4],a['gentle_step_target_error'][4],a['archived_post_error'][4],a['archived_velocity'][4]]
    lines.append(f"{a['t']} | "+' | '.join(f'{v:+.6f}' for v in values)+f" | {a['hold']}")
lines+=['',
'第36步J5目标已到+0.050054，早于实测越界。第37步实测+0.048865、保持16；第38步目标+0.053524把实测推到+0.050694，速度仍为+0.028056rad/s。第38步其他关节位置、七关节速度和开指均合格，无命令限幅。可见模型目标先向外，实测随后越界，支持动作偏移机制。',
'第32步完整查询固定了图像、因果历史、关节观测、k=10和噪声。第37步分叉保留第32步动作块的剩余命令，不擅自增加策略查询频率。','',
'第32步同输入交叉执行，仅检查接下来16步；专家分支执行至原生40。',
'状态来源 | 原有保持 | 分支 | 窗末或终止保持 | 首次清零步 | 执行步数']
for case,label in [('edge_907_37_32','补样前缀'),('control_907_37_32','对照前缀')]:
    for arm,name in [('archived','归档原动作'),('control','重算对照'),('edge','重算补样'),('expert','原快速专家'),('gentle','温和专家'),('hold','固定七关节专家')]:
        r=s[case]['branches'][arm]
        lines.append(f"{label} | {s[case]['start_hold']} | {name} | {r['end_hold']} | {r['first_break']} | {r['steps']}")
lines+=['',
'两组在对照前缀上都能延续保持，在补样前缀上都失败，表明此前累积的状态与历史偏离十分关键；这不是任一检查点在所有状态上恒优。不能从这组对照单独判定是哪一个输入特征导致模型输出不同。','',
'从第37步后的完全相同状态分叉，原有保持16。',
'分支 | 第38步J5目标 | 第38步J5实测 | 第38步J5速度 | 第38步保持 | 窗末/终止保持 | 执行步数']
for arm,name in [('archived','归档补样'),('control','同查询重算对照'),('edge','同查询重算补样'),('expert','快速专家全部关节'),('gentle','温和专家全部关节'),('hold','固定全部关节'),('archived_joint_gentle','归档仅J5温和纠回'),('archived_joint_expert','归档仅J5快速回位'),('archived_joint_hold','归档仅J5保持')]:
    a=steps('edge_907_37_37',arm)[0];r=s['edge_907_37_37']['branches'][arm]
    lines.append(f"{name} | {a['raw'][4]-rest[4]:+.6f} | {a['post']['q'][4]-rest[4]:+.6f} | {a['post']['qvel'][4]:+.6f} | {a['post']['finish_streak']} | {r['end_hold']} | {r['steps']}")
lines+=['',
'单关节替换只执行当前动作块剩余11步，不外推到后续自主40步。全关节温和/保持专家的完整成功说明此状态有可执行的稳定解，尚不能证明模型已经学会。','',
'训练覆盖和配额审计。907每组停止曝光均为400，初始回位窗口均50次。',
'907停止样本来源 | 对照曝光 | 补样曝光 | 对照动作MAE(rad) | 补样动作MAE(rad)']
for a,b in zip(d['coverage']['arms']['control']['summary907'],d['coverage']['arms']['edge']['summary907']):
    assert a['source']==b['source'];lines.append(f"{a['source']} | {a['exposures']} | {b['exposures']} | {a['fit_mae']:.6f} | {b['fit_mae']:.6f}")
lines+=['',
'补样组把907旧偏离纠偏的200次曝光全部替换为100次稳住和100次温和纠回。新907样本全部来自原L2的种子7。它们查询起点的J5正向误差最多+0.012694rad，J2误差为正；此次补样模型种子37第32步则为J5=+0.035401、J2=-0.028946、J3=+0.029103。缺口是联合状态与历史覆盖，不能只按单个J5数值配样。',
'907/7初始窗口J1动作MAE由对照0.008269增至补样0.035142rad，而该窗口曝光次数相同。该结果支持共享参数训练中的取舍，尚未证明是某一个新增样本单独导致。原完整回位4个窗口各50次，最后窗口仅1个有效动作；同预算下可把部分尾窗曝光分给首窗与旧纠偏。','',
'建议下一轮调整907配额并定向扩展数据，而不是只增加相似稳态样本数量。可预先固定一个同预算候选：907的400次停止曝光分为200完整回位、100旧偏离纠偏、50新稳住、50新温和纠回；完整回位的200次中首窗100、后续三个窗50/25/25。新增数据覆盖当前907/7和907/37的真实16步查询边界，特别是初始回位不足、正向J5和联合偏离、已经合格但持续外漂的状态；不把第37步临时专家分叉当作常规查询训练点。917、918的已修复样本配额、全部继续样本、总更新数和继续/停止总额保持原设置。此配额只是可检验候选，本轮未训练。',
'扩大有用的状态覆盖有可能修复问题，但并非数据量越多越必然成功。固定训练预算时，更多样本也会降低每类曝光；必须保留旧能力的采样份额，并用完整闭环确认共享参数没有再次伤及917、918或实际入篮。','',
'数值复现限制。原始失败的因果证据使用归档命令精确重放，每步q、qvel、原生保持均核对到1e-6。两组重新推理共享完全相同的输入摘要和噪声摘要，但与归档同模型动作存在如下最大差值，故重算与原动作分别报告。',
'查询 | 七关节最大重算动作差(rad) | 夹爪最大差(无量纲)']
for key,value in d['recomputation'].items():
    assert value['same_end_hold'] and value['same_first_signal']
    lines.append(f"{key} | {value['reproduction_max_arm_rad']:.9f} | {value['reproduction_max_gripper_unitless']:.9f}")
lines.append('本轮四个重算查询与各自归档窗口的窗末保持、首窗判定一致；这不等于整个闭环或任意重复推理都完全相同。')
lines+=['该差异的具体数值计算来源本轮未完全定位，未通过改阈值消除。未来验证应检查向内余量和重复推理的敏感性，原生0.05/40门槛不变。','',
'固定检查点的原成对验收成绩，非本轮新增整套复测。',
'组别 | 噪声种子 | 严格成对 | 实际下一颗入篮']
for arm,records in d['unchanged_checkpoint_acceptance'].items():
    for r in records:lines.append(f"{arm} | {r['seed']} | {r['strict_pairs']}/{r['pairs']} | {r['next_pick']}/{r['next_pick_total']}")
lines+=['补样组917/7、917/37、918/7、918/37仍沿用已验证通过的同一检查点。两组权重无更新，未把任何专家或单关节替换计入验收。两种子尚未各8/8，未启动留出集。','']
for arm,w in d['protocol']['weights'].items():lines.append(f"{arm} SHA256 {w['sha256']}")
lines.append('远端目录 /media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_N10_L2_907_diagnosis_20261118')
Path('outputs/harvestmem_v3_N10_L2_907_diagnosis_20261118_report.txt').write_text('\n'.join(lines)+'\n')

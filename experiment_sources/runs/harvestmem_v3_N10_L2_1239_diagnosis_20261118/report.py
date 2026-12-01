from pathlib import Path
import json
out=Path(__file__).resolve().parent;d=json.loads((out/'result.json').read_text());p=d['protocol']
assert json.loads((out/'status.json').read_text())['phase']=='complete'
assert json.loads((out/'extras_complete.json').read_text())['complete']
lines=[]
def add(x=''):lines.append(x)
def f(x):return f'{x:+.7f}'
names={'control':'原配额对照','rebalanced':'907重配额'}
add('N=10 L2 留出锚点1239冻结诊断　2026-11-18')
add()
add('两组检查点保持冻结。本轮只做轨迹重放、相同输入推理和专家/单关节反事实分叉，没有训练、补样入库、改配额或放宽验收阈值。')
add('主要问题是第4关节被推向休息位正方向之外，并在边缘和越界状态缺少充分反向纠偏；第6关节随后负向漂移。种子37的重配额组还存在初始第1关节速度超限，与第4关节位置越界先后衔接，导致始终没有合格保持步。')
add()
add('原生轨迹。位置阈值为各关节绝对误差≤0.05rad，速度≤0.05rad/s，连续40步，同时满足手指开度≥0.03m、绿灯和未抓物。')
add('组别/种子 | 首窗语义 | 最长保持 | J4首次越界步 | J6首次越界步 | 首次护栏裁剪步')
for name,x in d['traces'].items():add(f"{name} | {x['first_signal']} | {x['max_hold']}/40 | {x['first_J4_out']} | {x['first_J6_out']} | {x['first_guard_clip']}")
add('重配额组护栏裁剪首次在第440/445步，早于这些时刻的关键失败没有裁剪或投影，故首窗和早期保持失败不能归因于护栏。')
add()
add('关键越界步，关节误差和目标误差均相对标定休息位，单位rad。')
add('组别/种子/步 | J4实际误差 | J4目标误差 | J1速度rad/s | 位置超限关节 | 速度超限关节 | 保持')
for name,t in [('control_7',29),('control_7',30),('rebalanced_7',10),('rebalanced_7',11),('control_37',16),('rebalanced_37',15),('rebalanced_37',16),('rebalanced_37',17)]:
    s=d['traces'][name]['steps'][t-1];add(f"{name}/{t} | {f(s['error'][3])} | {f(s['target_error'][3])} | {f(s['velocity'][0])} | {s['badq']} | {s['badv']} | {s['hold']}")
add('锚点起始J4本来仅有约+0.000539rad误差。模型在其他关节回位时将J4推离休息位；这是停止动作形状/持续纠偏的问题。四个原始首窗均判为stop，计数语义没有翻错。')
add()
add('同状态对比遵守每16步查询一次动作的原协议。两组在相同物理状态、图像历史、count=10和噪声上生成动作块；中途分叉继续执行既有块，不新增查询。各步专家动作另按归档前状态计算，七关节完整数字见result.json的stepwise。')
add('同一查询状态 | 起始J4误差 | 对照第16动作J4目标 | 重配额第16动作J4目标 | 两组执行本块末保持')
pred=json.loads((out/'predictions.json').read_text())
for key,x in pred.items():
    s=d['summary'][key];a=x['commands']['control'][15][3]-p['rest'][3];b=x['commands']['rebalanced'][15][3]-p['rest'][3]
    add(f"{key} | {f(s['start_error'][3])} | {f(a)} | {f(b)} | {s['branches']['control']['end_hold']}/{s['branches']['rebalanced']['end_hold']}")
add('对照组在种子37自己的安全状态下可以维持；放到重配额组已经越界的状态后，也不能在本动作块内有效纠回。这说明原配额组的通过并不等于已经具备可靠的越界恢复能力。')
add()
add('完整专家分叉。fast为每步最大0.01rad插值，gentle为0.001rad，hold为保持接手时实测七关节位置。每个分叉均从相同状态重放，实际执行至原生finish_signal。')
add('分叉 | 初始保持 | fast达到40所用步数 | gentle达到40所用步数 | hold达到40所用步数')
for key,s in d['summary'].items():
    b=s['branches'];add(f"{key} | {s['start_hold']} | {b['expert']['steps']} | {b['gentle']['steps']} | {b.get('hold',{}).get('steps','不适用')}")
add('快速回位可能因速度超限清零原保持计数；温和回位和已合格时保持可分别检查回位能力与连续稳定能力。专家接手成功只证明状态可纠回，不计入模型严格验收。')
add()
add('原动作单关节干预。所有未列出的关节继续使用原归档命令；long分支最多延续96步。该续段是反事实动作干预，后续命令未按干预后的图像重新推理，不是部署方案或模型闭环成功率。')
add('从第16步的相同状态出发：对照/7仅纠正J4后36步达到40；重配额/37仅纠正J4后42步达到40；重配额/7仅纠正J4仍保持0，联合纠正J4/J6后73步达到40。后者仍经历J2/J1速度导致的中断，说明晚期还涉及其他关节运动，但J4/J6联合干预已足以在本固定命令续段完成停止。')
add('原始首窗互换：种子7将重配额的J4换为对照动作，首窗末保持0→4；对照换为重配额J4则4→0。种子37仅换J4可恢复位置合格但末保持仍0，仅换J1末保持也为0，联合换J1/J4才恢复末保持3。该结果区分了首窗速度与位置条件。')
add('分叉/干预 | 执行步数 | 本段最长保持 | 结束保持 | 首次清零步 | 末步位置/速度超限关节')
for key,s in d['summary'].items():
    for mode,x in s['branches'].items():
        if mode.startswith('archived_') or mode.startswith('exact_'):
            add(f"{key}/{mode} | {x['steps']} | {x['max_hold']} | {x['end_hold']} | {x['first_break']} | {x['last_badq']}/{x['last_badv']}")
add()
add('采样覆盖检查：查询状态中的七关节位置，不能代替完整图像/历史输入的相似性。')
add('组别 | 停止曝光总数 | 已采样状态J4最大正误差 | J4≥0.04且J6≤−0.03的曝光次数 | J4>0.05的曝光次数')
for a,x in d['coverage']['arms'].items():add(f"{names[a]} | 3200 | {f(x['max_error'][3])} | {x['j4_j6_combined_exposures']} | {x['j4_outside_exposures']}")
add('对照的上述边缘覆盖来自907/种子7/第64步的旧edge_gentle、edge_hold窗口及hold尾窗，各25次，共75次查询窗口曝光；尾窗仅3个有效动作，沿用原掩码。重配额将这些旧边缘样本的采样概率降为零，数据文件本身未删除。')
add('覆盖流失与同状态动作偏差增大一致，是重配额回退的具体证据；本轮联合改变了首窗比例、旧纠偏恢复、新状态替换，尚不能隔离每个改变的独立因果贡献。')
add()
add('补样判断：值得做针对状态覆盖的补样对照。优先保留原有J4正向/J6负向边缘稳住样本，再补将要越界和已经越界的温和纠偏；初始回位同时约束J1速度和本已接近休息位的J4。以原配额组为比较基线，保持907、917、918和全部k9回归检查、总预算及原门槛。当前证据不支持只增加更新数，或把旧边缘覆盖全部替换成更接近中心的新样本。')
add('1239来自episode146、布局5008f3cd409e1862500cd41d761b9515610bfe5e91a0b32822f3163854b62429，已经用于诊断。如果后续将其状态用于训练或按其结果调参，应将相应布局/episode列为开发证据，另保留未触碰的布局做独立留出验证。也可先在训练布局采相同J4/J6偏离区域，降低对单个留出失败的适配。')
add()
add('保留的严格验收记录。以下为冻结检查点此前已完成的完整评估，本轮没有重新运行全套训练/留出验收。')
add('组别/集合/种子 | 严格成对 | 首窗翻转 | k9实际下一颗入篮')
for a,sets in d['unchanged_checkpoint_acceptance'].items():
    for split,x in sets.items():
        for s in x['per_seed']:add(f"{names[a]}/{split}/{s['seed']} | {s['strict_pairs']}/{s['pairs']} | {s['boundary']}/{s['pairs']} | {s['next_pick']}/{s['next_pick_total']}")
        if split=='train':
            assert all(y['strict_pair'] and y['k10_hold']==40 for y in x['protected'])
add('两组907、917、918在种子7/37均保持原来的严格通过；全部要求真实下一颗入篮的k9评估仍属于同一未改变检查点。')
add()
errors=[x['reproduction_max_arm_rad'] for x in d['recomputation'].values()]
add(f'数值复现限制：九个查询的源模型重算关节命令与归档命令最大差值范围为{min(errors):.7f}至{max(errors):.7f}rad；两组同状态重算输入/噪声哈希一致。不能将微小临界差值直接当作训练效果，因此越界时刻引用原归档轨迹，因果干预同时保留原归档命令版本。')
for a,w in p['weights'].items():add(f"{names[a]} SHA256 {w['sha256']}\n{w['path']}")
add('检查点文件哈希、推理前后可训练参数内存摘要均不变；无优化器。所选分叉的原始前缀及对应动作块重放，执行动作逐值一致，q/qvel误差小于1e-6，原生保持计数逐步一致。')
add('范围：一个固定训练随机种子、两个评估噪声种子、一个留出布局；未验证补样后的模型收益、更多噪声种子或混合N泛化。')
add('诊断目录 '+str(out))
(out/'harvestmem_v3_N10_L2_1239_diagnosis_20261118_report.txt').write_text('\n'.join(lines)+'\n')

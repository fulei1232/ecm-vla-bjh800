# 事件关键帧微调：PatternLock + BinFill + VideoUnmaskSwap 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/finetune_kf_protocol_20261025.md`；生成于 2026-10-25T18:01:37.567664+00:00。完成 270/270 组。

判定：**PatternLock：三个 k 与 K0 的差都小于 δ，事件关键帧没有可见作用；BinFill：未定；VideoUnmaskSwap：未定**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 40450 个决策，不一致 0 个。

## 主对比（各任务分别，9 项 Holm 校正；成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| PatternLock F1 = K4 − K0 | -1.1 | [-3.3, +0.0] | [-3.3, +0.0] | 1.000 | 小于界限 δ |
| PatternLock F2 = K8 − K0 | -1.1 | [-3.3, +0.0] | [-3.3, +0.0] | 1.000 | 小于界限 δ |
| PatternLock F3 = K12 − K0 | +0.0 | [-3.3, +3.3] | [-2.2, +2.2] | 1.000 | 小于界限 δ |
| BinFill F1 = K4 − K0 | -8.9 | [-17.8, -1.1] | [-16.7, -2.2] | 0.400 | 未定 |
| BinFill F2 = K8 − K0 | -3.3 | [-8.9, +2.2] | [-7.8, +1.1] | 1.000 | 小于界限 δ |
| BinFill F3 = K12 − K0 | -5.6 | [-13.3, +1.1] | [-11.1, +0.0] | 1.000 | 小于界限 δ |
| VideoUnmaskSwap F1 = K4 − K0 | -4.4 | [-11.1, +1.1] | [-10.0, +0.0] | 1.000 | 小于界限 δ |
| VideoUnmaskSwap F2 = K8 − K0 | -6.7 | [-13.3, -1.1] | [-12.2, -1.1] | 0.400 | 未定 |
| VideoUnmaskSwap F3 = K12 − K0 | -2.2 | [-12.2, +7.8] | [-10.0, +5.6] | 1.000 | 小于界限 δ |

## 次要对比（单独一族，3 项 Holm 校正，不改变判定）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| PatternLock F4 = K0 − B16 | -5.6 | [-14.4, +1.1] | [-13.3, +0.0] | 0.576 | 未定 |
| BinFill F4 = K0 − B16 | +5.6 | [-2.2, +13.3] | [-1.1, +12.2] | 0.576 | 未定 |
| VideoUnmaskSwap F4 = K0 − B16 | +2.2 | [-6.7, +11.1] | [-4.4, +10.0] | 0.717 | 小于界限 δ |

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 90/90 | 21.1% | 661 | 30.0 | fail 66，success 19，timeout 5 |
| K4 | 90/90 | 20.0% | 613 | 33.0 | fail 68，success 18，timeout 4 |
| K8 | 90/90 | 20.0% | 596 | 30.5 | fail 68，success 18，timeout 4 |
| K12 | 90/90 | 21.1% | 613 | 31.0 | fail 67，success 19，timeout 4 |
| B16 | 90/90 | 26.7% | 722 | 35.0 | fail 62，success 24，timeout 4 |

## 各条件：BinFill

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 90/90 | 26.7% | 3283 | 492.0 | fail 55，success 24，timeout 11 |
| K4 | 90/90 | 17.8% | 3448 | 389.0 | fail 54，success 16，timeout 20 |
| K8 | 90/90 | 23.3% | 3078 | 373.5 | fail 57，success 21，timeout 12 |
| K12 | 90/90 | 21.1% | 3353 | 398.5 | fail 52，success 19，timeout 19 |
| B16 | 90/90 | 21.1% | 3291 | 450.5 | fail 61，success 19，timeout 10 |

## 各条件：VideoUnmaskSwap

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 90/90 | 14.4% | 4190 | 643.0 | fail 41，success 13，timeout 36 |
| K4 | 90/90 | 10.0% | 4755 | 1301.0 | fail 35，success 9，timeout 46 |
| K8 | 90/90 | 7.8% | 4249 | 644.0 | fail 44，success 7，timeout 39 |
| K12 | 90/90 | 12.2% | 4670 | 885.0 | fail 44，success 11，timeout 35 |
| B16 | 90/90 | 12.2% | 2928 | 295.5 | fail 60，success 11，timeout 19 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"B16": {"changed": 0, "near": 3, "near_uniform": 3}, "K0": {"changed": 0.0, "near": 4.0, "near_uniform": 4.0}, "K12": {"changed": 14.0, "near": 6.0, "near_uniform": 4.0}, "K4": {"changed": 14.0, "near": 6.0, "near_uniform": 5.0}, "K8": {"changed": 14, "near": 6, "near_uniform": 4}}
- 选帧审计：{"decisions": 40450, "mismatches": 0, "examples": []}
- 与 K0 的首次分叉：{"K4": {"identical": 0, "median_first": 0.0}, "K8": {"identical": 0, "median_first": 0.0}, "K12": {"identical": 0, "median_first": 0.0}, "B16": {"identical": 0, "median_first": 0.0}}

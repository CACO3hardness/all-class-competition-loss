# 干净划分同成本干预对照

日期：2026-11-08

## 对照定义

- 普通 6：PointNet++ clean seeds 0–5。
- 条件 3：随机三分区条件头 clean seeds 0–2。
- 异构 6：普通 seeds 0–2 + 条件 seeds 0–2。
- 所有比较保持六模型、六次前向成本。

## 总体结果

| Split | Method | OA | macro-F1 | balanced accuracy | errors |
|---|---|---:|---:|---:|---:|
| internal_test | single_ordinary_mean | 78.969% | 0.7241 | 69.476% | 351.0 |
| internal_test | single_targeted_mean | 78.570% | 0.7224 | 69.078% | 357.7 |
| internal_test | ordinary3_seed0_2 | 79.329% | 0.7289 | 69.554% | 345.0 |
| internal_test | ordinary6 | 80.228% | 0.7467 | 71.322% | 330.0 |
| internal_test | targeted3 | 79.089% | 0.7266 | 68.943% | 349.0 |
| internal_test | mixed6 | 79.389% | 0.7281 | 69.384% | 344.0 |
| official_test | single_ordinary_mean | 77.237% | 0.7710 | 73.502% | 439.3 |
| official_test | single_targeted_mean | 77.358% | 0.7715 | 73.456% | 437.0 |
| official_test | ordinary3_seed0_2 | 77.927% | 0.7741 | 73.611% | 426.0 |
| official_test | ordinary6 | 78.342% | 0.7780 | 73.985% | 418.0 |
| official_test | targeted3 | 77.202% | 0.7752 | 73.682% | 440.0 |
| official_test | mixed6 | 78.238% | 0.7775 | 73.980% | 420.0 |

## 固定异构组合 vs 六普通模型

| Split | Delta OA | 95% CI | Delta macro-F1 | Delta BA | fixes/harms | direction errors | sign-flip p |
|---|---:|---:|---:|---:|---:|---:|---:|
| internal_test | -0.839pp | [-1.678, -0.060] | -1.856pp | -1.938pp | 15/29 | 58->62 | 0.040 |
| official_test | -0.104pp | [-0.674, +0.466] | -0.050pp | -0.005pp | 15/17 | 86->90 | 0.860 |

## 普通 seed 子集稳健性

- internal_test: 20 个普通三 seed 子集中，异构模型 OA 胜出 2/20，macro-F1 胜出 0/20，BA 胜出 0/20。
- official_test: 20 个普通三 seed 子集中，异构模型 OA 胜出 1/20，macro-F1 胜出 13/20，BA 胜出 17/20。

## 解释规则

- 只有 OA、macro-F1、BA 同步提高且置信区间不跨零，才支持异构条件目标有额外贡献。
- OA 增益但 BA/macro-F1 下降，说明只是类别偏置变化。
- 目标方向错误下降但总体没有改善，说明错误转移。
- 若多数 seed 子集不胜出，固定组合的小幅收益不能作为稳定方法证据。

完整数据表：`outputs/targeted_intervention_comparison_2026-12-14.csv`

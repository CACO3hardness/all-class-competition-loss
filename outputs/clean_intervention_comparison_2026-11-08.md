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
| internal_test | single_conditional_mean | 78.490% | 0.7103 | 67.568% | 359.0 |
| internal_test | ordinary3_seed0_2 | 79.329% | 0.7289 | 69.554% | 345.0 |
| internal_test | ordinary6 | 80.228% | 0.7467 | 71.322% | 330.0 |
| internal_test | conditional3 | 79.569% | 0.7247 | 68.678% | 341.0 |
| internal_test | hetero6_ord0_2_cond | 79.389% | 0.7237 | 68.864% | 344.0 |
| official_test | single_ordinary_mean | 77.237% | 0.7710 | 73.502% | 439.3 |
| official_test | single_conditional_mean | 77.478% | 0.7657 | 72.924% | 434.7 |
| official_test | ordinary3_seed0_2 | 77.927% | 0.7741 | 73.611% | 426.0 |
| official_test | ordinary6 | 78.342% | 0.7780 | 73.985% | 418.0 |
| official_test | conditional3 | 78.394% | 0.7792 | 74.141% | 417.0 |
| official_test | hetero6_ord0_2_cond | 78.446% | 0.7815 | 74.303% | 416.0 |

## 固定异构组合 vs 六普通模型

| Split | Delta OA | 95% CI | Delta macro-F1 | Delta BA | fixes/harms | direction errors | sign-flip p |
|---|---:|---:|---:|---:|---:|---:|---:|
| internal_test | -0.839pp | [-1.498, -0.180] | -2.303pp | -2.458pp | 9/23 | 58->55 | 0.025 |
| official_test | +0.104pp | [-0.518, +0.725] | +0.345pp | +0.318pp | 19/17 | 86->88 | 0.873 |

## 普通 seed 子集稳健性

- internal_test: 20 个普通三 seed 子集中，异构模型 OA 胜出 5/20，macro-F1 胜出 0/20，BA 胜出 0/20。
- official_test: 20 个普通三 seed 子集中，异构模型 OA 胜出 15/20，macro-F1 胜出 20/20，BA 胜出 20/20。

## 解释规则

- 只有 OA、macro-F1、BA 同步提高且置信区间不跨零，才支持异构条件目标有额外贡献。
- OA 增益但 BA/macro-F1 下降，说明只是类别偏置变化。
- 目标方向错误下降但总体没有改善，说明错误转移。
- 若多数 seed 子集不胜出，固定组合的小幅收益不能作为稳定方法证据。

完整数据表：`outputs/clean_intervention_comparison_2026-11-08.csv`

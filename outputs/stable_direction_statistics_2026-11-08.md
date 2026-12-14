# 14 个共同稳定方向的区间与外部确认

日期：2026-11-08

## 方法

- 稳定方向由 clean internal test 的跨 seed、跨架构规则冻结。
- internal 95% CI 使用对象级参数 bootstrap，并保留三个 seed。
- 官方 test 只用于冻结方向的外部确认和多重检验校正。
- 二项检验使用三个 seed 中最保守的 seed，零假设为混淆率不超过 5%。
- BH-FDR 对 28 个 architecture-direction 检验统一校正。

## 结果

| 架构 | 方向 | Internal mean [95% CI] | Official mean [95% CI] | min seed | BH q | confirmed |
|---|---|---:|---:|---:|---:|---|
| pointnet2_ssg | `ball->armchair` | 31.37% [17.65, 46.08] | 15.00% [9.00, 21.33] | 13.00% | 0.00683 | yes |
| pointnet2_ssg | `captain->armchair` | 20.20% [9.07, 33.33] | 16.00% [7.33, 25.33] | 14.00% | 0.0275 | yes |
| pointnet2_ssg | `captain->vertical_back` | 8.08% [0.00, 18.18] | 12.00% [4.67, 20.67] | 12.00% | 0.0661 | no |
| pointnet2_ssg | `club->easy` | 14.98% [8.21, 23.19] | 8.67% [4.00, 13.67] | 7.00% | 0.345 | no |
| pointnet2_ssg | `dining->straight` | 9.42% [4.35, 15.22] | 15.00% [9.00, 21.67] | 13.00% | 0.00683 | yes |
| pointnet2_ssg | `high->straight` | 5.26% [0.00, 13.16] | 3.33% [0.33, 7.33] | 3.00% | 0.923 | no |
| pointnet2_ssg | `ladder_back->dining` | 13.89% [5.56, 24.07] | 20.67% [11.33, 30.67] | 14.00% | 0.0275 | yes |
| pointnet2_ssg | `ladder_back->straight` | 12.96% [3.70, 24.07] | 4.67% [0.67, 9.33] | 4.00% | 0.866 | no |
| pointnet2_ssg | `ladder_back->vertical_back` | 13.89% [4.63, 24.07] | 5.33% [1.33, 10.67] | 4.00% | 0.866 | no |
| pointnet2_ssg | `longue->armchair` | 13.67% [8.00, 20.00] | 11.67% [6.00, 17.67] | 11.00% | 0.0275 | yes |
| pointnet2_ssg | `morris->armchair` | 28.99% [13.04, 46.38] | 35.33% [24.00, 47.33] | 32.00% | 2.05e-08 | yes |
| pointnet2_ssg | `morris->easy` | 8.70% [0.00, 18.84] | 14.67% [6.00, 24.67] | 14.00% | 0.0275 | yes |
| pointnet2_ssg | `rex->dining` | 9.84% [3.83, 16.94] | 6.33% [2.33, 11.00] | 4.00% | 0.866 | no |
| pointnet2_ssg | `vertical_back->straight` | 6.55% [2.98, 11.01] | 8.33% [3.67, 13.67] | 7.00% | 0.345 | no |
| dgcnn | `ball->armchair` | 24.51% [12.75, 37.25] | 14.33% [8.67, 20.67] | 13.00% | 0.00683 | yes |
| dgcnn | `captain->armchair` | 22.22% [11.11, 34.34] | 18.67% [10.00, 28.00] | 14.00% | 0.0275 | yes |
| dgcnn | `captain->vertical_back` | 7.07% [0.00, 16.16] | 10.00% [2.00, 20.00] | 10.00% | 0.171 | no |
| dgcnn | `club->easy` | 12.56% [6.76, 19.32] | 12.33% [7.00, 18.33] | 10.00% | 0.0564 | no |
| dgcnn | `dining->straight` | 10.51% [5.07, 16.67] | 11.67% [6.33, 17.67] | 10.00% | 0.0564 | no |
| dgcnn | `high->straight` | 5.26% [0.00, 13.16] | 3.67% [0.67, 7.33] | 3.00% | 0.923 | no |
| dgcnn | `ladder_back->dining` | 27.78% [15.74, 41.67] | 22.67% [12.00, 34.00] | 22.00% | 0.000277 | yes |
| dgcnn | `ladder_back->straight` | 12.96% [3.70, 24.07] | 3.33% [0.00, 8.67] | 2.00% | 0.923 | no |
| dgcnn | `ladder_back->vertical_back` | 10.19% [3.70, 18.52] | 2.67% [0.00, 7.33] | 2.00% | 0.923 | no |
| dgcnn | `longue->armchair` | 12.33% [6.67, 18.33] | 12.00% [6.33, 18.00] | 11.00% | 0.0275 | yes |
| dgcnn | `morris->armchair` | 28.99% [11.59, 47.83] | 40.67% [28.67, 53.33] | 34.00% | 4.28e-09 | yes |
| dgcnn | `morris->easy` | 7.25% [0.00, 15.94] | 17.33% [8.00, 27.33] | 12.00% | 0.0661 | no |
| dgcnn | `rex->dining` | 10.38% [3.81, 18.58] | 6.33% [2.33, 11.33] | 6.00% | 0.512 | no |
| dgcnn | `vertical_back->straight` | 12.20% [7.14, 18.15] | 9.67% [5.00, 15.00] | 6.00% | 0.512 | no |

## 汇总

- 28 个架构方向检验中，BH-FDR 后外部确认：12 个。
- 外部确认的 unique 类对数量：7。

完整数值见 CSV。对于未通过外部确认的方向，论文应保留为internal-stable but externally weaker，不能强行宣称普遍成立。

## 注意

该检验是条件性外部确认：方向及其阈值已经由内部数据冻结，因此适合检验稳定性，不等价于完全独立的方向发现。

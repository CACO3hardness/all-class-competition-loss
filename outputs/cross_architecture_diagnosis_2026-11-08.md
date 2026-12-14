# Chair 跨架构诊断结果

日期：2026-11-08

## 协议

- 数据：冻结的 Chair 70/15/15 对象级划分。
- 本报告中的测试为 1669 个内部留出对象，不是官方 test。
- 架构：PointNet++ SSG 与 DGCNN，各 3 seeds。
- 稳定方向：真实类支持不少于 20；平均方向混淆率至少 5%；每个 seed 至少 3%；至少 2/3 seeds 达到 5%。

## 总体性能

| 架构 | OA | macro-F1 | balanced accuracy | 错误数 |
|---|---:|---:|---:|---:|
| PointNet++ SSG | 78.650% | 0.7185 | 68.959% | 356.3 |
| DGCNN | 79.489% | 0.6999 | 66.545% | 342.3 |

## 混淆一致性

- PointNet++ 稳定方向数：25
- DGCNN 稳定方向数：18
- 两架构共同稳定方向数：14
- 全部支持数不少于 20 的方向上，平均混淆率 Spearman 相关：`0.7450`
- 两架构 Top-20 方向重合数：`15/20`

共同稳定方向：

- `ball -> armchair`
- `captain -> armchair`
- `captain -> vertical_back`
- `club -> easy`
- `dining -> straight`
- `high -> straight`
- `ladder_back -> dining`
- `ladder_back -> straight`
- `ladder_back -> vertical_back`
- `longue -> armchair`
- `morris -> armchair`
- `morris -> easy`
- `rex -> dining`
- `vertical_back -> straight`

## 目标类对

| 方向 | 支持 | PointNet++ | DGCNN |
|---|---:|---:|---:|
| `armchair->ball` | 237 | 2.11% | 1.27% |
| `ball->armchair` | 34 | 31.37% | 24.51% |
| `armchair->easy` | 237 | 3.09% | 4.64% |
| `easy->armchair` | 148 | 5.18% | 4.73% |
| `armchair->morris` | 237 | 1.13% | 0.14% |
| `morris->armchair` | 23 | 28.99% | 28.99% |
| `ball->high` | 34 | 0.98% | 0.00% |
| `high->ball` | 38 | 3.51% | 5.26% |
| `easy->morris` | 148 | 0.45% | 0.90% |
| `morris->easy` | 23 | 8.70% | 7.25% |

## 输出

- 完整方向性混淆表：`outputs/cross_architecture_stable_directions_2026-11-08.csv`

## 暂定解释

- DGCNN 的平均 OA 更高，但 PointNet++ 的平均 macro-F1 和 balanced accuracy 更高，说明两架构的错误分布不同。
- 只有跨架构共同稳定的方向才适合作为后续机制分析的主证据；单架构稳定方向应保留为架构特定现象。
- 本节不直接证明局部信息缺失或信息存在，需与逐层探针和同成本干预审计联合解释。

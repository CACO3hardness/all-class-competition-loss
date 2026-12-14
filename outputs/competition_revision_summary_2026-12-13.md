# Competition Revision Analysis

Date: 2026-12-13

## Main comparison

Restricted two-class balanced accuracy minus full 33-class balanced accuracy on the same objects.

| Architecture | Split | Zero-margin BA | Validation-threshold BA | Full BA | Competition loss | Loss 95% CI | Third-class rate | Recoverable rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pointnet2_ssg | internal_test | 88.55% | 90.06% | 73.89% | 14.66 pp | [13.78, 15.52] | 18.29% | 14.65% |
| pointnet2_ssg | official_test | 89.17% | 90.72% | 74.01% | 15.16 pp | [14.39, 15.90] | 18.78% | 15.15% |
| dgcnn | internal_test | 88.82% | 90.21% | 73.46% | 15.35 pp | [14.48, 16.31] | 18.77% | 15.33% |
| dgcnn | official_test | 89.23% | 90.65% | 73.83% | 15.40 pp | [14.63, 16.15] | 18.94% | 15.39% |

## All-pair distribution

| Architecture | Split | Pairs | All mean loss | Selected mean loss | Selected percentile |
|---|---|---:|---:|---:|---:|
| pointnet2_ssg | internal_test | 528 | 28.13 pp | 14.66 pp | 18.8% |
| pointnet2_ssg | official_test | 528 | 23.06 pp | 15.16 pp | 18.2% |
| dgcnn | internal_test | 528 | 30.69 pp | 15.35 pp | 19.3% |
| dgcnn | official_test | 528 | 24.83 pp | 15.40 pp | 16.1% |

## Matched-cost controls

| Split | Method | Restricted BA | Full BA | Competition loss | OA change vs ordinary 6 | OA change 95% CI | fixes/harms |
|---|---|---:|---:|---:|---:|---:|---:|
| internal_test | ordinary6 | 89.21% | 75.26% | 13.95 pp |  | | |
| internal_test | conditional3 | 88.56% | 75.08% | 13.48 pp |  | | |
| internal_test | mixed6 | 88.57% | 74.40% | 14.16 pp | -0.839 pp | [-1.498, -0.180] | 9/23 |
| official_test | ordinary6 | 89.50% | 75.41% | 14.09 pp |  | | |
| official_test | conditional3 | 89.56% | 75.12% | 14.44 pp |  | | |
| official_test | mixed6 | 89.41% | 75.31% | 14.09 pp | +0.104 pp | [-0.518, +0.725] | 19/17 |

## Conditional-head scope

- Random conditional group: rex, straight, vertical_back.
- Parameter increase: 7,967 parameters, or 0.48% relative to the ordinary PointNet++ model.
- The conditional model shares the same backbone and adds one linear group head; it does not add an additional point encoder.

## Multiple-testing dependence sensitivity

- Benjamini-Hochberg retained 12 of 28 tests, covering 7 unique directions.
- Benjamini-Yekutieli, valid under arbitrary dependence, retained 6 tests, covering 4 unique directions.

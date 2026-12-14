# Post-hoc Logit Adjustment

Date: 2026-12-13

Bias: negative log training-class prior, mean-centred. Alpha is selected on the validation split only.

| Model set | Split | Alpha | Baseline BA | Corrected BA | Delta BA | Baseline pair loss | Corrected pair loss | Delta pair loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pointnet2_ssg | internal_test | 1.40 | 68.96% | 76.39% | +7.43 pp | 14.66 pp | 20.99 pp | +6.33 pp |
| pointnet2_ssg | official_test | 1.40 | 73.18% | 77.18% | +4.00 pp | 15.16 pp | 20.35 pp | +5.20 pp |
| dgcnn | internal_test | 1.32 | 66.54% | 76.59% | +10.04 pp | 15.35 pp | 19.74 pp | +4.39 pp |
| dgcnn | official_test | 1.32 | 72.20% | 79.14% | +6.94 pp | 15.40 pp | 19.77 pp | +4.37 pp |
| ordinary6 | internal_test | 1.30 | 71.32% | 81.74% | +10.42 pp | 13.95 pp | 20.08 pp | +6.13 pp |
| ordinary6 | official_test | 1.30 | 73.98% | 78.65% | +4.67 pp | 14.09 pp | 19.19 pp | +5.09 pp |

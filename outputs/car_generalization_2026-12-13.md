# FG3D Car Generalization

Directions were selected on Car validation across five seeds and evaluated once on the Car official test.

Common stable directions: 13

| Architecture | Directions | Full BA | Restricted BA | Competition loss | Outside-class rate | Recovered rate |
|---|---:|---:|---:|---:|---:|---:|
| pointnet2_ssg | 13 | 70.83% | 87.18% | 16.35 pp | 18.59% | 16.38% |
| dgcnn | 13 | 69.88% | 85.98% | 16.10 pp | 18.65% | 16.09% |

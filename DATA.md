# Data Notes

The original FG3D meshes and sampled point clouds are not redistributed in this
repository. They should be obtained from the original FG3D data source and
processed with `diagnostic/prepare_fg3d_category.py`.

This repository includes:

- Deterministic split metadata and manifests.
- Geometry feature summaries used for probe comparisons.
- Frozen prediction/logit files needed to reproduce all reported competition
  loss, FDR, intervention, prior-adjustment and Car results.
- Manuscript tables and figure source data.

The frozen prediction files are sufficient to reproduce the paper analyses
without retraining the models.

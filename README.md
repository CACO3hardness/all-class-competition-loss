# All-Class Competition Loss in Lightweight Fine-Grained Point-Cloud Recognition

This repository contains the analysis code and frozen prediction files used
for the manuscript:

> All-Class Competition Loss in Lightweight Fine-Grained Point-Cloud Recognition

The study measures the difference between balanced accuracy restricted to a
diagnostic class pair and balanced accuracy from the full 33-class decision.
It combines cross-seed and cross-architecture confirmation, held-out FDR
analysis, error decomposition, an FG3D Car confirmation, and matched-cost
intervention controls.

## Included

- PointNet++ SSG and DGCNN training/evaluation modules.
- Frozen validation, internal-test and official held-out prediction files.
- Chair and Car analysis scripts.
- FDR, FWER, class-prior, conditional-head and pair-level analyses.
- Final manuscript tables, figures and source-data summaries.
- The JEI manuscript and cover letter in `paper/`.

## Not included

- The original FG3D meshes and point clouds. Obtain these from the original
  FG3D data source.
- Model checkpoints (`*.pt`) and extracted probe features, which are large and
  can be regenerated from the training scripts.
- Render-only PNG previews and TIFF production intermediates.
- Third-party paper PDFs.

## Repository layout

```text
analysis/                  Final paper analyses
analysis/exploratory/      Additional post-hoc aggregation controls
diagnostic/                Training, evaluation and model code
scripts/                   Data split and evaluation entry points
work/data/                 Frozen split metadata and manifests
work/results/              Frozen prediction files for Chair
work/car/results/          Frozen prediction files for Car
outputs/                   Reported tables, figures and analysis summaries
paper/                     JEI manuscript and cover letter
```

## Environment

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

GPU training requires a CUDA-compatible PyTorch installation. The frozen
prediction files allow all manuscript statistics and figures to be reproduced
without retraining.

## Reproduce the paper analyses

Run commands from the repository root:

```bash
python analysis/analyze_cross_architecture.py
python analysis/stable_direction_statistics.py
python analysis/analyze_competition_revision.py
python analysis/analyze_cluster_fwer.py
python analysis/analyze_car_generalization.py
python analysis/analyze_posthoc_adjustment.py
python analysis/analyze_targeted_interventions.py
python analysis/analyze_targeted_pair_metrics.py
python analysis/create_revision_figures_all.py
```

The scripts read the frozen files under `work/results/` and write regenerated
summaries under `outputs/`.

## Training

Prepare an FG3D category with:

```bash
python diagnostic/prepare_fg3d_category.py Chair \
  --download-dir /path/to/fg3d/downloads \
  --output-dir /path/to/Chair_1024
```

Inspect training options with:

```bash
python -m diagnostic.train_controlled_baseline --help
python -m diagnostic.train_public_baseline --help
```

The manuscript's clean Chair split can be rebuilt from an existing FG3D Chair
manifest with:

```bash
python scripts/prepare_clean_chair_split.py \
  --source-dir /path/to/Chair_1024 \
  --output-dir work/data/Chair_clean70_15_15
```

## Data and prediction files

`work/results/` contains the frozen predictions used by the final analyses.
Each NPZ file contains labels, object identifiers, logits and predictions.
The split metadata and object-level manifests are included under `work/data/`
and `data/fg3d/`.

## Citation

If you use this code, cite the manuscript listed in `CITATION.cff`.

## Contact

Xianning Zhao  
School of Information Science and Engineering, Lanzhou University  
zhxianning@lzu.edu.cn

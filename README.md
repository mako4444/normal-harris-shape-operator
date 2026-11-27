# What Multi-View Aggregation Measures

Code for the experiments of Chapter 5, *What Multi-View Aggregation Measures: Rendered Saliency and
Surface Curvature*, of the PhD thesis *Image Detectability as 3D Saliency for Visual Localization*
(Han Sun).

## Setup

Tested with Python 3.12, PyTorch 2.12 (nightly, CUDA 12.8), PyTorch3D 0.7.9 (commit d9839a9) and an RTX 5090.
`environment.yml` lists the versions. Any recent PyTorch with a matching PyTorch3D build should work.

All commands run from the repository root.

Data:

| What | Where | Used by |
|---|---|---|
| ShapeNetCore.v2 (from shapenet.org) | any path, passed as `--shapenet_root` | Experiment 3 data, overview figure |
| SuperPoint weights: `bash scripts/download_superpoint.sh` | `data/superpoint_v1.pth` | Experiment 2, SuperPoint row |
| `e3_targets` (https://doi.org/10.5281/zenodo.24580645): `bash scripts/download_data.sh` | `data/e3_targets/` | Experiment 3 |

`data/e3_targets/` holds the single-view responses of the 369 ShapeNet models of Experiment 3, as
used for the thesis. Step 1 of Experiment 3 below regenerates them. The GPU rasterizer breaks depth
ties between coincident faces in arbitrary order, so a rebuild is not bit-identical on every model.

## Experiment 1: the constant on analytic surfaces

```bash
python -m experiments.e1_constant                # outputs/e1/e1_results.csv
python -m tables.tab_e1                          # Table 5.1
python -m figures.fig_e1_ratio                   # Figure 5.4
python -m figures.fig_e1_surfaces                # Figure 5.3
```

## Experiment 2: relaxing the assumptions

```bash
python -m experiments.e2_assumptions             # outputs/e2/e2_results.csv
python -m experiments.e2_superpoint --weights data/superpoint_v1.pth
python -m experiments.e2_perspective_sweep       # excess under perspective projection against the distance
python -m tables.tab_e2                          # Table 5.2
python -m figures.fig_e2_layouts                 # Figure 5.5
```

## Experiment 3: view budgets and training targets

```bash
# 1. single-view responses of the ShapeNet models (skip if data/e3_targets is downloaded)
python -m experiments.e3_build_targets --shapenet_root /path/to/ShapeNetCore.v2

# 2. view budget
python -m experiments.e3_budget_analytic
python -m experiments.e3_budget_shapenet
python -m tables.tab_e3_budget                   # Table 5.3

# 3. training targets: 2 networks x 8 targets x 3 seeds
bash scripts/run_e3_training.sh
python -m tables.tab_e3_targets                  # Table 5.4
```

## Other figures and numbers

```bash
python -m figures.fig_overview --shapenet_root /path/to/ShapeNetCore.v2   # Figures 5.1 and 5.2
python -m experiments.closed_form_checks          # constants and fractions quoted in the text
```

Outputs go to `outputs/`. `splits/e3_models.csv` lists the ShapeNet models of Experiment 3.

## Licence

See `LICENSE`. ShapeNet and the SuperPoint weights are subject to their own terms.

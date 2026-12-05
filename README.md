# Reproducibility package for the first major revision

This folder reproduces the numerical values reported in the revised manuscript. Run from this directory with:

```powershell
python revision_experiments.py
```

The only Python dependency is NumPy. The script uses fixed seed `2026` and writes CSV files to `results/`.

## Data and experimental scope

`wine_quality/winequality-red.csv` is the red-wine component of the UCI Wine Quality data set (Cortez et al., 2009; DOI: 10.24432/C56S3T). The measurements are point-valued. The code constructs narrow vertex intervals and bootstrap-correlation edge intervals exactly as described in Section 5.

The controlled benchmark is a mechanism-matched simulation: its target depends on both attribute interactions and interval uncertainty. It is used to test the benefit of modelling those two mechanisms jointly. The public-data benchmark is reported separately and is not used to tune or select a favourable data set.

## Output-to-manuscript map

| Output | Manuscript location |
| --- | --- |
| `legacy_table9_audit.csv` | Numerical audit underlying Reviewer 1, Comment 3; it is not quoted as a manuscript result |
| `example_nominal_matrices.csv` | Tables 5--7 and the matrices in Sections 3.2--3.5 |
| `example_nominal.csv` | Table 7 |
| `example_grid_all_125.csv` | Complete parameter grid underlying Section 3.6 |
| `example_sensitivity.csv` | Table 8 |
| `example_structural_weights.csv` | Structural-weight rows of Table 9 |
| `example_attribute_weights.csv` | Attribute-weight rows of Table 9 |
| `example_monotone_transforms.csv` | Monotone-support-map rows of Table 9 |
| `example_matrix_variation.csv` | Matrix-variation statement in Section 3.6 |
| `example_perturbation.csv` | Interval-endpoint perturbation statement in Section 3.6 |
| `example_propagation_depth.csv` | Multi-step and restart comparison in Section 3.7 |
| `controlled_interaction_summary.csv` | Table 10 |
| `controlled_interaction_replications.csv` | Thirty replications underlying Table 10 |
| `controlled_interaction_contrasts.csv` | Paired contrasts and positive-replication counts discussed after Table 10 |
| `controlled_interaction_design.csv` | Controlled-benchmark design and fixed parameters in Section 4 |
| `realdata_design.csv` | Public-data split and interval construction in Section 5 |
| `realdata_attribute_design.csv` | Feature directions and calibration-derived weights in Section 5 |
| `realdata_benchmarks.csv` | Table 11 |
| `realdata_topologies.csv` | Table 12 |
| `realdata_rank_reversal.csv` | Rank-reversal paragraph in Section 5 |
| `runtime_scaling.csv` | Runtime paragraph in Section 5 |

## Method definitions in the code

- GGG-MADM uses the monotone family `pi_q(x)=x^q` and the confidence-preserving interaction matrix defined in the revised manuscript.
- Grey TOPSIS omits graph propagation.
- Grey DEMATEL-TOPSIS uses prominence from `N(I-N)^(-1)` to modify the common attribute weights.
- ANP-weighted Grey TOPSIS uses the stationary distribution of the conditional graph to modify the common attribute weights.
- The fuzzy-graph baseline propagates support once without a greyness discount and then applies support-only TOPSIS.

The exploratory tuning scripts used during development are intentionally not part of the delivered package; the retained `revision_experiments.py` is the final fixed protocol that generates every delivered CSV.

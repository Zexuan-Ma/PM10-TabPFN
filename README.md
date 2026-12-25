# Historical Label and Chemical Information Requirements for Extending PMF-Derived PM₁₀ Source Estimates

How much historical information does a monitoring site need to estimate later source contributions? What happens when a site loses specific chemical measurements?

This repository contains the Python scripts and configurations used to study these questions across 16 European sites, 2,102 observations and 86 site–source regression tasks. We compared TabPFN-3, XGBoost, CatBoost and Random Forest.

**Start with the figures.** The [plotting script](figures/draw.py) runs on the included aggregate tables. The training and analysis scripts document the original batch workflows and require additional study inputs.

[Experiments](experiments/) · [Supplementary analysis](supplement/) · [Statistical analysis](analysis/)

## Study design

Each task represents one site and one source. We sorted observations by sampling date within each site and used the first 80% as the historical training pool. All three experiments used the same later 20% for evaluation. The targets are existing retrospective PMF estimates from the full monitoring record. This workflow evaluates temporal extension at sites with historical labels.

| Analysis | Procedure | Manuscript outputs |
| --- | --- | --- |
| Full historical information | Compare four models using all available historical labels and chemical inputs. | Tables S1–S3 |
| Historical label reduction | Retain nested subsets of 10%, 30%, 50% and 70% and compare them with the full-history baseline. | Figure 2, Figure S1, Tables S4–S5 |
| Test-time chemical masking | With fitted models held fixed, progressively mask the first one to five ranked positions for each source. Skip unavailable species without substituting others. | Figure 3, Figure S2, Tables S6–S8 |
| Chemical groups | Mask predefined measurement groups and evaluate the combined effects of reduced labels and missing measurements for TabPFN-3. | Table S9 |

The species rankings and underlying study compilation come from [Liu et al. (2025)](https://doi.org/10.1016/j.envres.2025.121659). Each task's nMAE divides its test MAE by the population standard deviation of the PMF reference values in the complete historical pool. Overall estimates average repetitions within each task, then sources within each site, then sites with equal weights.

## Source guide

| Directory | Role |
| --- | --- |
| [Historical label runs](experiments/legacy_label_budget/) and [baseline and masking runs](experiments/legacy_experiments1_3/) | Original TabPFN-3 and XGBoost batches |
| [Swiss sites](experiments/swiss5/) and [additional sites](experiments/remaining3/) | Additional training and evaluation batches |
| [Tree baselines](experiments/catboost_rf_16sites/) | CatBoost and Random Forest tuning, fitting and evaluation |
| [Prediction checks](experiments/current_16site_analysis/) | Verify saved predictions and compare model outputs |
| [Supplement](supplement/) | Restore fitted models, apply measurement-group masks and summarize results |
| [Analysis](analysis/) | Aggregate task metrics, compare models and export tables |

## Inputs and environments

The original experiments ran in separate batches. The initial batches cover a different cohort from the final analysis. The final cohort combines eight retained sites, five Swiss sites and three additional sites. The [archive merge script](experiments/merge_13_site_archives.py) handles the intermediate 13-site stage.

Training and numerical analysis require the corresponding batch inputs, including chemical measurements and PMF reference values, task definitions, sampling assignments, manifests, and model resources. Some scripts also read archived predictions, experiment logs or fitted models. These files and third-party model weights are excluded. The only data files supplied for plotting are aggregate tables and a color scale.

| Workload | Environment used for study runs |
| --- | --- |
| TabPFN-3 and XGBoost | Python 3.11.18, tabpfn 8.1.0, PyTorch 2.6.0+cu124, XGBoost 3.2.0 |
| CatBoost and Random Forest | Python 3.12.13, CatBoost 1.2.8, scikit-learn 1.9.0 |

The TabPFN-3 runs used the pretrained regression checkpoint `tabpfn-v3-regressor-v3_default.ckpt` with eight ensemble members. The tree models used three-fold expanding-window validation on historical observations.

The repository preserves batch-specific directory conventions. Local absolute paths have been replaced with relative paths. Review each batch's input requirements before running it. End-to-end training and table regeneration have not been tested in this distributed layout.

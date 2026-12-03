![Interpretable Clinical Classification with Kolmogorov-Arnold Networks](assets/banner_interpretable_clinical_class.png)

# Interpretable Clinical Classification with Kolmogorov-Arnold Networks

This repository accompanies our paper, **accepted for publication in _Big Data and Cognitive Computing_ (BDCC)**. The [preprint is available on arXiv](https://doi.org/10.48550/arXiv.2509.16750).

We investigate two KAN-based classifiers for structured health data:

- **Logistic-KAN** uses compositions of learned univariate functions to model nonlinear relationships and feature interactions.
- **KAAM** uses additive spline-based feature contributions, supporting symbolic formulas, contribution plots, feature importance and patient-level comparisons.

The benchmark compares **nine models**: logistic regression, random forest, MLP, NAM, Logistic-KAN, KAAM, EBM, XGBoost and LightGBM. NAM supports binary and multiclass classification; EBM allows interactions.

## Contents

- [Installation](#installation)
- [Analyze the saved results](#analyze-the-saved-results)
- [Run the experiments](#run-the-experiments)
- [Recalculate metrics without training](#recalculate-metrics-without-training)
- [Symbolic approximation and interpretability](#symbolic-approximation-and-interpretability)
- [Files and outputs](#files-and-outputs)
- [Citation](#citation)
- [Contact](#contact)

## Installation

Use **Python 3.11**. Experimental library versions are pinned in [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/Patricia-A-Apellaniz/classification_with_kans.git
cd classification_with_kans
python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies and, if needed, JupyterLab:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
```

Run the commands below from the **repository root**. Dataset files are in [`data/`](data/); Breast Cancer is loaded through scikit-learn.

## Analyze the saved results

Saved results are available in [`results_metrics/current/`](results_metrics/current/) and [`results_symbolic/`](results_symbolic/).

Start JupyterLab from the repository root:

```bash
python -m jupyterlab
```

Open the analysis notebooks and run their cells in order:

- [`results_tables.ipynb`](src/results_tables.ipynb)
- [`results_analysis.ipynb`](src/results_analysis.ipynb)
- [`class_distribution.ipynb`](src/class_distribution.ipynb)
- [`statistical_analysis.ipynb`](src/statistical_analysis.ipynb)
- [`symbolic_analysis.ipynb`](src/symbolic_analysis.ipynb)

These notebooks read saved results without training. Use their first configuration cell to select the input folder, datasets, models and metrics. For a separate experiment run, update `RESULTS_DIR` accordingly.

## Run the experiments

### 1. Configure the run

Execution settings are defined in [`get_config()` in src/utils.py](src/utils.py). Select `models` and `datasets` there, and review:

| Setting | Meaning |
| --- | --- |
| `train` | `True` runs experiments; `False` only reads saved result tables |
| `hp_search` | `False` fits with saved JSON parameters; `True` performs hyperparameter search |
| `sample_sizes` | `None` selects every configured size; a list such as `[100, 1000]` selects available matching sizes |
| `experiment_jobs` | Concurrent dataset × model × size experiment processes |
| `n_jobs` | Parallelism within hyperparameter search |
| `calculate_bootstrap` | Whether to calculate bootstrap metrics after prediction |
| `n_bootstrap` | Bootstrap replicates; the paper uses 1,000 |
| `results_folder` | Destination for the run's result dictionaries |

Selected hyperparameters are included in [`configurations/`](configurations/). The loader supports both size-indexed model JSON files and individual `<model>/<size>.json` files. Model identifiers are `lr`, `rf`, `mlp`, `nam`, `kan` (Logistic-KAN), `kan_gam` (KAAM), `ebm`, `xgboost` and `lightgbm`.

| Tasks | Development sizes |
| --- | --- |
| Heart, Diabetes-H, Diabetes-130 | 100, 500, 1,000, 5,000, 10,000 |
| Obesity, Obesity-Bin | 100, 500, 1,000, 1,688 |
| Breast Cancer | 100, 455 |

Models share task-specific test observations and nested development subsets. Imputation and scaling are fitted on the available development subset and applied to test. Results store the indices and preprocessing parameters.

### 2. Run a small validation first

```bash
python src/main_performance.py --smoke-test
```

This fits **logistic regression at N=100 for each configured dataset**, without hyperparameter search, and saves results under `results_metrics/smoke_test/`. It checks the data-to-result workflow, rather than exercising every model.

### 3. Train with the saved hyperparameters

For example, set these values in `get_config()`:

```python
args['train'] = True
args['hp_search'] = False
args['sample_sizes'] = None
args['experiment_jobs'] = 5
```

**Existing result files are skipped.** Because completed benchmark results are included, use a new `results_folder` to perform fresh training. Inside the performance-path configuration, for example:

```python
args['results_folder'] = os.path.join(base_folder, 'results_metrics', 'replication')
```

Then run:

```bash
python src/main_performance.py
```

The script reports the total experiment tasks and progress as they complete, distinguishing newly trained tasks from reused files. Parallelism is configured in `src/utils.py`; `main_performance.py` does not expose a `--jobs` flag.

For a background run on Linux/macOS:

```bash
nohup python -u src/main_performance.py > main_performance.log 2>&1 &
```

After completion, use the notebooks above to inspect results and export tables and figures. To print saved tables without training, set `args['train'] = False`, select the appropriate `results_folder`, and run the same script.

### Optional: repeat hyperparameter search

Saved configurations are sufficient for training; a new search is optional. To search at the paper's reference sizes:

```python
args['train'] = True
args['hp_search'] = True
args['sample_sizes'] = [1000, 455]
```

Use a fresh output folder, since existing files are skipped even when search is enabled. Search uses the configured three-fold cross-validation and stores selected parameters in each result's `hyperparameters` field. It does not automatically rewrite the versioned configuration JSON files.

## Recalculate metrics without training

Each current-format result stores `y_test`, `y_pred`, `y_proba`, class order, hyperparameters, preprocessing and split information, and separate hyperparameter-search, final-training and inference times. When bootstrap has been calculated, it also contains `metric_mean` and `metric_ci`.

To recalculate metrics from one saved prediction file:

```bash
python -m src.recalculate_metrics results_metrics/current/1000/heart/kan_gam.pkl results_metrics/recalculated/1000/heart/kan_gam.pkl
```

The input is preserved and the output must be a new file. Bootstrap resamples held-out observations with fixed predictions; it does not retrain the model. Reported limits are the 2.5th and 97.5th percentiles.

## Symbolic approximation and interpretability

To repeat the five-task symbolic experiment reported in the paper:

```bash
python -m src.symbolic_experiment --jobs 5 --datasets heart diabetes_h obesity obesity_bin breast_cancer
```

This trains one KAAM per selected dataset at development N=1,000 (455 for Breast Cancer), selects symbolic functions and compares spline, symbolic and two-decimal representations on the same test observations. It saves results in `results_symbolic/` and reports dataset-level progress. Matching existing results are reused; `--overwrite` requests a new run. Open [`symbolic_analysis.ipynb`](src/symbolic_analysis.ipynb) afterward.

For patient-level visualizations, follow [`use_case.ipynb`](src/use_case.ipynb). For repeated-fit consistency and EBM comparisons, follow [`use_case_extended.ipynb`](src/use_case_extended.ipynb); its first configuration cell controls seeds, parallel jobs, grids and bootstrap counts. These notebooks execute training and symbolic extraction, unlike the saved-result analysis notebooks.

Batch interpretability exports are also available through:

```bash
python src/main_interpretability.py
```

Interpretability outputs are stored under `results_interpretability/`, grouped by dataset and analysis. The [interactive Heart interface is available on Hugging Face Spaces](https://huggingface.co/spaces/marElizo/classification_with_kans).

## Files and outputs

```text
assets/                          Repository banner
configurations/                  Selected hyperparameters by task, model and size
data/                            Dataset files
src/                             Scripts, models and analysis notebooks
results_metrics/current/         Included benchmark predictions and metrics
  <size>/<dataset>/<model>.pkl
results_metrics/figures/          Exported analysis figures
results_symbolic/                Included symbolic-comparison results
results_interpretability/        Model-inspection outputs and use-case caches
```

Historical result dictionaries outside `results_metrics/current/` may use an earlier format. The supplied analysis notebooks use current-format results; metric recalculation requires predictions and probabilities, not just an old aggregate score and interval.

## Citation

If you use this work, please cite the accepted BDCC article:

```bibtex
@article{almodovar2026interpretable,
  title     = {Interpretable Clinical Classification with {Kolmogorov--Arnold Networks}},
  author    = {Almod{\'o}var, Alejandro and Apell{\'a}niz, Patricia A. and
               Elizo, Mar and Garrido, Alba and Fern{\'a}ndez-Salvador, Fernando and
               Zazo, Santiago and Parras, Juan},
  journal   = {Big Data and Cognitive Computing},
  publisher = {MDPI},
  year      = {2026},
  note      = {Accepted for publication}
}
```

The DOI, volume and article number will be added when publication details are available. The [arXiv preprint](https://doi.org/10.48550/arXiv.2509.16750) remains available in the meantime.

## Contact

- **Alejandro Almodóvar** — [alejandro.almodovar@upm.es](mailto:alejandro.almodovar@upm.es)
- Patricia A. Apellániz — [patricia.alonsod@upm.es](mailto:patricia.alonsod@upm.es)
- Mar Elizo — [mar.ealonso@upm.es](mailto:mar.ealonso@upm.es)

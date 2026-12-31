# FYP: Machine Failure Prediction Using a Tuned Random Forest and Model Averaging for Automated Predictive Maintenance

Software-only project on the public AI4I 2020 dataset (10,000 machine records, 339 failures).
It cleans and analyses the data, compares ten machine-learning methods, builds a tuned Random
Forest (feature engineering + grid-search tuning + decision threshold chosen on validation). In FYP2 the
tuned Random Forest is averaged with two other tree models (Extra Trees and gradient boosting), and that
average runs inside an automated alert-and-work-order application. Everything is free and runs on a normal
laptop or Google Colab. No hardware is needed.

**Online app:** https://fyp-machine-failure-prediction.streamlit.app  ·  **Code:** this repository

## Quick start

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python -m fyp_pdm.cleaning            # 10 cleaning checks -> data/ai4i2020_clean.csv, results/cleaning/
python -m fyp_pdm.compare_algorithms  # ~10 min: 10 methods + tuned RF steps M0-M3 + hybrids -> results/tables/
python -m fyp_pdm.train_modified_rf   # ~10 min: tuned Random Forest, 5 splits -> results/model/final_model.joblib
python -m fyp_pdm.ensemble            # ~1 min: DEPLOYED MODEL, average of three -> results/model/ensemble_model.joblib
python -m fyp_pdm.replay --average    # replay 2,000 test records through the alert engine -> results/ensemble/replay/
python -m fyp_pdm.proposal_figures    # all proposal figures -> results/figures/
python -m pytest -q                   # unit tests
streamlit run app/streamlit_app.py    # the application (needs a saved model)
```

Optional: `python -m fyp_pdm.replicate_p1` re-implements the protocol of Su and Tseng [1].
Most of the run time is the grid search (about 25 minutes in total on a 2-core machine).

If the app shows a scikit-learn version warning, run `python -m fyp_pdm.live_train` (or double-click
`run_training_live.bat`) on your machine. It rebuilds the models with your version.

## Windows one-click (FYP2)

| Double-click | What it does |
| --- | --- |
| `run_training_live.bat` | Trains the tuned Random Forest live on this laptop, prints every step and all 120 grid-search fits, then trains the three-model average used by the app. Saves `deploy_model.joblib` and `ensemble_laptop.joblib` in `results/model/` |
| `run_app.bat` | Starts the monitoring application at http://localhost:8501 (Overview, Live monitor, Check one machine, Batch prediction, Maintenance log, Model performance, Training data, Real machine). Alerts and work orders are saved in `results/deployment/` on the laptop. Online, every visitor gets a private log |
| `run_tests.bat` | Runs the 24 automated tests |

The first run creates a Python environment in `%USERPROFILE%\fyp_live_venv` (needs Python 3 and internet once).

FYP2 robustness study (20 splits x 5 models, Wilcoxon tests): `python -m fyp_pdm.robustness --budget=125` (repeat until done), then `python -m fyp_pdm.robustness --summary`.
Fair 20-split robustness used in the FYP2 report: `python -m fyp_pdm.fair_robustness` then `python -m fyp_pdm.fair_robust_figures`.


## Data check and maintenance rules (FYP2)

| Command | Question it answers |
| --- | --- |
| `python -m fyp_pdm.data_study` (~9 min) | Is AI4I 2020 clean, do its labels follow its documented rules, and would more or cleaner training data help? Results in `results/data_study/` |
| `python -m fyp_pdm.cost_study` (~20 s) | Which threshold is cheapest when a missed failure costs more than a false alarm? Results in `results/cost/` |
| `python -m fyp_pdm.tool_wear_rule` (~2 s) | When should the tool be changed, because tool-wear failures are random and the model cannot predict them? Results in `results/tool_wear/` |
| `python -m fyp_pdm.fyp2_figures` | Draws the four figures of these studies |

## Real-machine validation (FYP2): MetroPT-3

`python -m fyp_pdm.realdata_metropt` tests the same tuning steps on MetroPT-3 (real air-compressor data from a
Metro do Porto train, UCI dataset 791, doi 10.24432/C5VW3R, CC BY 4.0). Download the CSV from UCI into
`data/metropt3/` first (it is 218 MB, so it is not stored in this repository). Evaluation is leave-one-failure-out
over the four air-leak failures in the maintenance reports; the train's own LPS alarm is not an input.
Results: `results/realdata/` and `results/figures/fig12_realdata_timeline.png`.

## Folder map

| Path | What it is |
| --- | --- |
| `data/ai4i2020.csv` | The dataset (CC BY 4.0). SHA-256 is in `data/README.md` |
| `notebooks/01_data_cleaning_and_EDA.ipynb` | Colab notebook: cleaning + exploratory data analysis, no setup needed |
| `fyp_pdm/config.py` | Seeds, split sizes, alert settings, documented engineering limits |
| `fyp_pdm/data.py` | Load, validate, split (60/20/20 stratified) |
| `fyp_pdm/cleaning.py` | Data cleaning (10 checks) and the cleaning log |
| `fyp_pdm/features.py` | Engineered features (power, temperature difference, strain) + the leakage guard |
| `fyp_pdm/evaluate.py` | Metrics, threshold choice, bootstrap intervals, recall by failure mode |
| `fyp_pdm/compare_algorithms.py` | Evidence for the method: 10 methods, tuned RF steps, hybrids |
| `fyp_pdm/train_modified_rf.py` | The tuned Random Forest, 5 splits, saved model |
| `fyp_pdm/ensemble.py`, `ensemble_realdata.py` | FYP2: the deployed average of three tree models, and its test on MetroPT-3 (results in `results/ensemble/`) |
| `fyp_pdm/monitor.py` | Alert engine: input checks, NORMAL / WARNING / CRITICAL, work orders |
| `fyp_pdm/replay.py` | Simulated data stream + equality, quality and speed checks |
| `fyp_pdm/proposal_figures.py` | All figures used in the FYP1 proposal |
| `fyp_pdm/figures.py`, `fyp_pdm/experiments.py` | Earlier feature study (kept for reference; not needed for the proposal) |
| `fyp_pdm/replicate_p1.py` | Own re-implementation of the protocol of Su and Tseng [1] |
| `fyp_pdm/realdata_metropt.py`, `realdata_figures.py` | FYP2: real-machine validation on MetroPT-3 |
| `fyp_pdm/robustness.py` | FYP2: 20-split comparison of five models with Friedman and Wilcoxon tests |
| `fyp_pdm/imbalance_study.py`, `imbalance_figures.py`, `wireframe.py` | FYP1 corrections: no balancing vs 50:50 undersampling vs 50:50 SMOTE for every model (run all with `RUN_IMBALANCE_STUDY.bat`), and the app wireframe |
| `fyp_pdm/fair_comparison.py`, `fair_figures.py` | Fair comparison of 10 methods: same splits, inputs, 36-setting grid, 5-fold CV by PR-AUC and threshold rule for every model |
| `fyp_pdm/fair_robustness.py`, `fair_robust_figures.py` | FYP2: the same fair rules over 20 splits for RF, decision tree, gradient boosting and standard RF (results in `results/fair_robust/`) |
| `fyp_pdm/live_train.py` | FYP2: live, step-by-step training on the laptop; writes the forest and the deployed average |
| `fyp_pdm/data_study.py`, `cost_study.py`, `tool_wear_rule.py`, `fyp2_figures.py` | FYP2: dataset audit and training-data study, cost threshold, planned tool change, and their figures |
| `fyp_pdm/explain.py` | FYP2: how much every input raised or lowered one prediction (path contributions, they add up exactly to the probability) |
| `app/streamlit_app.py` | The application (8 pages) |
| `tests/test_project.py` | Unit tests |
| `docs/VIVA_PREP.md` | Questions you must be able to answer at the proposal defence |
| `results/` | Generated tables, figures, logs, model |

## Results at a glance (mean +- SD over 5 test splits; seed 42 in brackets)

- Standard Random Forest: F1 0.688 +- 0.076 (0.661).
- Tuned Random Forest: F1 0.885 +- 0.021 (0.906); precision 0.983 (0.967); recall 0.806 (0.853).
- Each step: feature engineering +0.180, tuning +0.010, threshold +0.007. Hybrids (SMOTE + RF 0.793,
  k-means + RF 0.868) and class weights (0.815) do not beat it.
- Algorithm comparison (raw inputs): RF 0.729, gradient boosting 0.724, neural network 0.698,
  SVM 0.616, KNN 0.551, logistic regression 0.506, k-means 0.226, Isolation Forest 0.144.
- Recall by failure type: power 98.9 %, overstrain 98.9 %, heat 93.2 %, tool wear 2.2 % (random by design).
- **Deployed average of three models:** F1 0.897 on 20 new splits against 0.875 for the tuned forest alone (better on 15, equal on 2,
  worse on 3). The gain is small and not proven: p = 0.24 after correction for overlapping splits and for two candidates. Over all 40
  splits: 0.902 against 0.880, false alarms 1.0 against 1.9 and missed failures 11.3 against 13.1 per 2,000 records.
  Main split (seed 42): 57 of 68 failures caught with no false alarm (forest alone: 58 of 68 with 2 false alarms).
- Replay of the average: 2,000 records, 57 CRITICAL (all real failures) + 15 WARNING, identical to offline, median 9.7 ms per record on a cloud computer.
- Replay of the tuned forest alone: 60 CRITICAL (58 real failures) + 8 WARNING, identical to offline, median 10.7 ms per record.
- Fair 20 splits (FYP2 report, moved search ranges): tuned RF 0.883 +- 0.035, decision tree 0.871, gradient boosting 0.862, standard RF 0.708.
  RF, the tree (p = 0.36) and boosting (p = 0.32) are level on F1. RF leads the tree on PR-AUC (0.914 against 0.892, p = 0.027).
  These p-values are corrected for overlapping splits (Nadeau and Bengio). Table: `results/report_27dec/summary_20splits.csv`.
  The first run, before the ranges moved, is in `results/fair_robust/` (0.882 / 0.881 / 0.847).
- Training data (FYP2, 20 splits, deployed settings): retraining on 8,000 records changes F1 by +0.005 (p = 0.62) and removing the
  contradicting labels by -0.004 (p = 0.67). Neither is a clear gain. The documented failure rules alone reach F1 0.919.
- Tool-change rule (FYP2): changing the tool at 195 min avoids all 46 tool-wear failures in the data, if the new tool does not fail.
- Cost threshold (FYP2): a lower threshold only pays off reliably once one missed failure costs about 30 false alarms for the tuned forest (saving 29 %, p = 0.014)
  and about 40 for the average (31 %, p = 0.005, 40 splits).
- Earlier 20-split study with a 24-setting grid: tuned RF with engineered inputs F1 0.884 +- 0.033, better than standard RF (0.708), tuned RF on raw inputs (0.756),
  tuned XGBoost (0.831) and tuned HistGB (0.852) with the same inputs. Its Wilcoxon p-values (< 0.001) are not corrected
  for overlapping splits, so do not use them to claim that RF beats boosting.
- MetroPT-3 real data (FYP2, leave-one-failure-out): tuned RF on raw inputs detected 4 of 4 air leaks at 0.52 false
  alarms per week; the engineered inputs did not help on this machine (tuned RF with engineered inputs 3 of 4, 1.75 per week).
  The average of three models on raw inputs also detected 4 of 4, but at 1.11 false alarms per week, so its advantage did not carry over.

## Read this before you submit

1. The proposal is a starting point. You must understand every part and be able to explain it in your own words.
2. Check your university's rule on AI assistance and declare it if required.
3. AI4I 2020 is synthetic. The MetroPT-3 test has only four real failures, so report its results with that limit.
4. Open the five papers and confirm each sentence you cite. See `docs/VIVA_PREP.md`.
5. The stop command and work orders are simulated. No real equipment is controlled.

Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, doi 10.24432/C5HS5C (CC BY 4.0).

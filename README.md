# Classifying an Operational Healthy-Lifestyle Index from Synthetic Fitness-Tracker Data

Analysis code for the manuscript *"Classifying an Operational Healthy-Lifestyle Index from
Synthetic Fitness-Tracker Data: A Comparison of Five Machine Learning Models"* (Journal of
Technology in Behavioral Science, under revision).

The code builds a rule-based healthy-lifestyle index from fitness-tracker features. It then
compares five classifiers on how well they reproduce that index: Logistic Regression,
Random Forest, XGBoost, CatBoost and Multi-Layer Perceptron. The label is a thresholded
weighted sum of the predictors, so it is an operational, non-clinical index. It is not a
measured health outcome.

## Contents

| Path | What it is |
|---|---|
| `run_analysis.py` | Complete pipeline: preprocessing, index construction, record-level, user-level and temporal splits, Random Forest tuning, all five models, Brier score / log loss, and the sensitivity analysis |
| `round4_checks.py` | Second-revision checks: expected calibration error and Brier-score decomposition (Table 5), and the training-only label construction check |
| `notebooks/original_analysis.ipynb` | Original analysis notebook, with its outputs, used for the first submission |
| `results/` | Outputs of the full run reported in the revised manuscript (Tables 2, 4, 5 and 6); `results/round4/` holds the outputs of `round4_checks.py` |
| `figures/make_figure2.py` | Draws Figure 2 (sample derivation) from `results/dataset_summary.json` |
| `requirements.txt` | Package versions used for the revision run |
| `data/README.md` | How to get the dataset |

## Data

Get the dataset from Kaggle. It is not stored in this repository.

- **Fitness Tracker Dataset** by AJ: https://www.kaggle.com/datasets/smayanj/fitness-tracker-dataset
- **Version and file:** Version 1, released 5 August 2025. One file, `fitness_tracker_dataset.csv`: 1,000,000 rows, 72,395,254 bytes.
- **License:** CC0 Public Domain.

Put `fitness_tracker_dataset.csv` in `data/`.

## Run

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_analysis.py data/fitness_tracker_dataset.csv --out results
```

The full run took about 70 minutes on a 4-core laptop. Options:

- `--sample 0.1`: quick trial on 10% of users.
- `--inspect`: report the dataset facts only.
- `--no-retune`: tune Random Forest once and reuse those settings on the other splits.

The second-revision checks run separately (about 75 minutes):

```
python round4_checks.py data/fitness_tracker_dataset.csv --out results/round4
```

## Analysis summary

1. Remove rows dated 2025. This leaves 731,000 records (1 Jan 2023 – 31 Dec 2024) from 999 simulated users. Each user has several records per day.
2. Code the categorical variables as ordinal values:
   - mood, workout type, weather and location (see `CATEGORICAL` in the script)
   - "None" means no workout and is coded 0
3. Build the index:
   - Z-score the numeric features (means and SDs from the full 731,000-record sample, before splitting).
   - Combine them with the ordinal codes using the weights in `WEIGHTS`.
   - Min–Max scale the result (minimum and maximum from the full sample).
   - Label records healthy if the score is ≥ 0.5. This gives 352,582 healthy records (48.2%).
4. Split the data three ways, each 60/20/20 for train/validation/test:
   - **Record-level:** random, with `random_state=42`.
   - **User-level:** `GroupShuffleSplit` by `user_id`.
   - **Temporal:** by date.
5. Tune Random Forest with `RandomizedSearchCV` (3-fold) on each split. Fit the other models with fixed settings.
6. Report the following for every model and split: accuracy, precision, recall, F1, AUC, Brier score and log loss.
7. Second-revision checks (`round4_checks.py`):
   - expected calibration error (10 equal-width bins) and the Murphy decomposition of the Brier score
     (reliability, resolution, uncertainty) on the record-level test split;
   - a training-only label: the Z-score means/SDs and the Min–Max bounds are estimated on each
     training subset only and applied unchanged to the validation and test subsets.
8. Run the sensitivity analysis:
   - equal weights
   - heart rate removed
   - heart rate reversed
   - thresholds of 0.45 and 0.55
   - a median split

## Reproducibility notes

- All splits and models use `random_state=42`. The record-level results reproduce the
  original submission's Table 3 to within 0.1 percentage points. For example, Logistic
  Regression reaches 99.97% in both, and tuned Random Forest 94.75% vs 94.76%.
- The original notebook ran in Python 3.12 (Anaconda). It used XGBoost 2.1.3, CatBoost
  1.2.7, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1 and Matplotlib 3.8.4. The revision run
  used the versions in `requirements.txt`.
- `multi_class='multinomial'` is omitted from Logistic Regression because recent
  scikit-learn versions removed the argument. For a binary target, this changes the
  results only marginally.

## Citation

If you use this code, please cite the article (citation details to be added on publication).

## License

Code: MIT License (see `LICENSE`). Dataset: CC0, from its Kaggle author.

"""
Complete analysis for:
"Classifying an Operational Healthy-Lifestyle Index from Synthetic Fitness-Tracker Data"

Reproduces the original pipeline in notebooks/original_analysis.ipynb exactly (2025 rows
removed, mappings, weights, full-data Z-score + Min-Max label, 80/20 then 75/25 split,
model settings, RF grid) and adds the following analyses:
  * dataset facts (sample derivation, users, records per user, "None" workouts)
  * sensitivity of the engineered label (agreement, Cohen's kappa, LR/RF acc)  -> Table 2
  * record-level / user-level / temporal split performance (accuracy, AUC)     -> Table 4
  * Brier score and log loss for all five models                               -> Table 5
  * RF search space + tuned hyperparameters, settings of the other models      -> Table 6
  * package versions

USAGE
    python run_analysis.py data/fitness_tracker_dataset.csv            (full run, ~1-2 h)
    python run_analysis.py data/fitness_tracker_dataset.csv --sample 0.1   (quick trial)
    python run_analysis.py data/fitness_tracker_dataset.csv --inspect      (dataset facts only)
Results -> ./results/summary.md (+ CSV tables)

DESIGN NOTE
The engineered label is defined ONCE on the full 731,000-record sample, exactly as
in the original analysis, so every split is evaluated on identical labels and only
the train/test partition changes. Model inputs are the same standardised/encoded
features as in the original (StandardScaler fitted on the full sample).
"""
import argparse
import json
import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, cohen_kappa_score,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
SEED = 42

# =============================================================================
# CONFIGURATION (copied from "FYP code 3.ipynb")
# =============================================================================
COL_USER, COL_DATE = "user_id", "date"
DATE_MAX = "2024-12-31"          # notebook cell 3: rows from 2025 removed

NUMERIC = ["steps", "calories_burned", "distance_km", "active_minutes",
           "sleep_hours", "heart_rate_avg"]
CATEGORICAL = {
    "mood": {"Stressed": 0, "Tired": 1, "Neutral": 2, "Happy": 3},
    # "None" in the CSV = no workout (the notebook read it as NaN and filled "No Workout")
    "workout_type": {"No Workout": 0, "None": 0, "Walking": 1, "Cycling": 2, "Yoga": 3,
                     "Gym Workout": 4, "Running": 5, "Swimming": 6},
    "weather_conditions": {"Fog": 0, "Rain": 1, "Snow": 2, "Clear": 3},
    "location": {"Other": 0, "Home": 1, "Office": 2, "Park": 3, "Gym": 4},
}
FEATURES = NUMERIC + list(CATEGORICAL)   # same order as the notebook's X
WEIGHTS = {"steps": 0.15, "calories_burned": 0.10, "active_minutes": 0.15,
           "sleep_hours": 0.20, "heart_rate_avg": 0.15, "distance_km": 0.10,
           "mood": 0.15, "workout_type": 0.10, "weather_conditions": 0.05, "location": 0.05}
THRESHOLD = 0.5

RF_GRID = {"n_estimators": [50, 100], "max_depth": [10, 20], "min_samples_split": [5, 10],
           "min_samples_leaf": [2, 4], "max_features": ["sqrt"], "bootstrap": [True]}


def make_models():
    """Exactly the notebook's settings (cell 44). multi_class='multinomial' is omitted
    because recent scikit-learn removed it; for a binary target lbfgs fits the same model
    up to regularisation scaling."""
    return {
        "Logistic Regression": LogisticRegression(solver="lbfgs", max_iter=1000, random_state=SEED),
        "Random Forest (untuned)": RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
        "CatBoost": CatBoostClassifier(verbose=0, random_state=SEED, thread_count=-1),
        "Multi-Layer Perceptron": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=SEED),
    }


# =============================================================================
def load(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    return df


def encode(df):
    out = df.copy()
    for col, m in CATEGORICAL.items():
        out[col] = out[col].astype(str).str.strip().map(m)
        bad = df.loc[out[col].isna(), col].unique()
        if len(bad):
            raise SystemExit(f"Unmapped categories in {col}: {list(bad)}")
    return out


def standardise(df):
    """Notebook cell 27: Z-score the numeric columns on the full sample."""
    X = df[FEATURES].astype(float).copy()
    X[NUMERIC] = (X[NUMERIC] - X[NUMERIC].mean()) / X[NUMERIC].std(ddof=0)
    return X


def make_label(X, weights=WEIGHTS, threshold=THRESHOLD, median=False):
    """Notebook cells 31-32: weighted sum -> Min-Max -> threshold."""
    raw = sum(w * X[c] for c, w in weights.items() if w != 0)
    score = (raw - raw.min()) / (raw.max() - raw.min())
    thr = score.median() if median else threshold
    return (score >= thr).astype(int).values


def evaluate(model, X, y):
    p = model.predict_proba(X)[:, 1]
    yhat = model.predict(X).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"accuracy": 100 * accuracy_score(y, yhat), "f1_macro": 100 * f1_score(y, yhat, average="macro"),
            "auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def tune_rf(X, y):
    """Notebook cells 55-56: RandomizedSearchCV (n_iter=50 -> all 16 combos), 3-fold, 30% sample."""
    Xs, _, ys, _ = train_test_split(X, y, train_size=0.3, random_state=SEED)
    search = RandomizedSearchCV(RandomForestClassifier(class_weight="balanced", random_state=SEED),
                                RF_GRID, n_iter=50, scoring="accuracy", cv=3,
                                random_state=SEED, n_jobs=-1)
    search.fit(Xs, ys)
    return search.best_params_, 100 * search.best_score_


# ---- splits -----------------------------------------------------------------
def split_record(df):
    """Notebook cell 43: 80/20, then 75/25 of the 80 -> 60/20/20."""
    idx = np.arange(len(df))
    trv, te = train_test_split(idx, test_size=0.2, random_state=SEED)
    tr, va = train_test_split(trv, test_size=0.25, random_state=SEED)
    return tr, va, te, {}


def split_user(df):
    g = df[COL_USER].values
    idx = np.arange(len(df))
    trv, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(idx, groups=g))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(trv, groups=g[trv]))
    tr, va = trv[a], trv[b]
    assert not (set(g[tr]) & set(g[te])) and not (set(g[tr]) & set(g[va])) and not (set(g[va]) & set(g[te]))
    return tr, va, te, {f"users_{k}": int(len(set(g[v]))) for k, v in (("train", tr), ("val", va), ("test", te))}


def split_temporal(df):
    d = df[COL_DATE].values
    days = np.sort(np.unique(d))
    c1, c2 = days[int(round(0.6 * len(days))) - 1], days[int(round(0.8 * len(days))) - 1]
    tr, va, te = np.where(d <= c1)[0], np.where((d > c1) & (d <= c2))[0], np.where(d > c2)[0]
    f = lambda x: pd.Timestamp(x).strftime("%d %B %Y")
    one = np.timedelta64(1, "D")
    return tr, va, te, {"train_dates": f"{f(days[0])} to {f(c1)}", "val_dates": f"{f(c1 + one)} to {f(c2)}",
                        "test_dates": f"{f(c2 + one)} to {f(days[-1])}"}


def run_split(name, df, X, y, splitter, retune, rf_params):
    tr, va, te, info = splitter(df)
    info.update(n_train=len(tr), n_val=len(va), n_test=len(te),
                healthy_pct_test=float(100 * y[te].mean()))
    cv = None
    if retune or rf_params is None:
        t = time.time()
        rf_params, cv = tune_rf(X.iloc[tr], y[tr])
        print(f"   RF tuned ({time.time()-t:.0f}s): {rf_params}  CV acc {cv:.2f}%", flush=True)
    models = make_models()
    models["Random Forest (tuned)"] = RandomForestClassifier(class_weight="balanced", random_state=SEED,
                                                             n_jobs=-1, **rf_params)
    rows, fitted = [], {}
    for mname, m in models.items():
        t = time.time()
        m.fit(X.iloc[tr], y[tr])
        rv, rt = evaluate(m, X.iloc[va], y[va]), evaluate(m, X.iloc[te], y[te])
        rows.append({"split": name, "model": mname, **{f"test_{k}": v for k, v in rt.items()},
                     **{f"val_{k}": v for k, v in rv.items()}, "fit_seconds": round(time.time() - t)})
        print(f"   {mname:<26} test acc {rt['accuracy']:6.2f}%  AUC {rt['auc']:.4f}  Brier {rt['brier']:.4f}  "
              f"logloss {rt['log_loss']:.4f}  ({time.time()-t:.0f}s)", flush=True)
        fitted[mname] = m
        if mname.startswith("Random Forest") and name != "record-level":
            fitted[mname] = None  # free memory
    return pd.DataFrame(rows), rf_params, cv, info, fitted


def sensitivity(df, X, y, rf_params):
    tr, va, te, _ = split_record(df)
    specs = [("Original (Table 1 weights; threshold 0.5)", y),
             ("Equal coefficients", make_label(X, {k: 0.1 for k in WEIGHTS})),
             ("Average heart rate removed", make_label(X, {**WEIGHTS, "heart_rate_avg": 0.0})),
             ("Average heart rate reversed (-0.15)", make_label(X, {**WEIGHTS, "heart_rate_avg": -0.15})),
             ("Threshold 0.45", make_label(X, threshold=0.45)),
             ("Threshold 0.55", make_label(X, threshold=0.55)),
             ("Median split", make_label(X, median=True))]
    rows = []
    for name, ya in specs:
        lr = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=SEED).fit(X.iloc[tr], ya[tr])
        rf = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1,
                                    **rf_params).fit(X.iloc[tr], ya[tr])
        r = {"specification": name, "healthy_pct": 100 * ya.mean(),
             "agreement_pct": 100 * (ya == y).mean(), "cohen_kappa": cohen_kappa_score(y, ya),
             "LR_accuracy": 100 * accuracy_score(ya[te], lr.predict(X.iloc[te])),
             "RF_accuracy": 100 * accuracy_score(ya[te], rf.predict(X.iloc[te]))}
        rows.append(r)
        print(f"   {name:<44} healthy {r['healthy_pct']:5.1f}%  agree {r['agreement_pct']:6.2f}%  "
              f"kappa {r['cohen_kappa']:.3f}  LR {r['LR_accuracy']:.2f}%  RF {r['RF_accuracy']:.2f}%", flush=True)
        del rf
    return pd.DataFrame(rows)


def versions():
    v = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "scikit-learn": sklearn.__version__}
    for mod in ("xgboost", "catboost"):
        v[mod] = __import__(mod).__version__
    return v


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of users (trial runs only)")
    ap.add_argument("--no-retune", action="store_true", help="reuse record-level RF params on other splits")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    full = load(a.csv)
    df = full[full[COL_DATE] <= DATE_MAX].copy()
    per_user = df.groupby(COL_USER).size()
    per_user_day = df.groupby([COL_USER, COL_DATE]).size()
    s = {
        "source_records": len(full), "source_date_range": f"{full[COL_DATE].min().date()} to {full[COL_DATE].max().date()}",
        "excluded_after_2024": int((full[COL_DATE] > DATE_MAX).sum()),
        "records": len(df), "users": int(df[COL_USER].nunique()), "days": int(df[COL_DATE].nunique()),
        "records_per_day": int(df.groupby(COL_DATE).size().iloc[0]) if df.groupby(COL_DATE).size().nunique() == 1 else "varies",
        "records_per_user_mean": round(float(per_user.mean()), 1),
        "records_per_user_min": int(per_user.min()), "records_per_user_max": int(per_user.max()),
        "user_day_pairs": int(len(per_user_day)), "max_records_same_user_same_day": int(per_user_day.max()),
        "workout_none": int((df["workout_type"].astype(str) == "None").sum()),
        "other_missing": {k: int(v) for k, v in df.isna().sum().items() if v},
        "duplicate_rows": int(df.duplicated().sum()),
        "versions_this_run": versions(),
    }
    print(json.dumps(s, indent=2, default=str), flush=True)
    if a.inspect:
        return

    df = encode(df).sort_values([COL_USER, COL_DATE], kind="mergesort").reset_index(drop=True)  # notebook cell 14
    X = standardise(df)
    y = make_label(X)
    s["healthy_n"], s["healthy_pct"] = int(y.sum()), round(100 * y.mean(), 2)
    print(f"Healthy: {y.sum():,} ({100*y.mean():.2f}%)  [original notebook: 352,582]", flush=True)
    if a.sample < 1.0:  # label is computed on the full sample first, then users are subsampled
        keep = df[COL_USER].drop_duplicates().sample(frac=a.sample, random_state=SEED)
        m = df[COL_USER].isin(keep).values
        df, X, y = df[m].reset_index(drop=True), X[m].reset_index(drop=True), y[m]

    results, infos, rfp, cvs, fitted_rec, rf_fixed = [], {}, {}, {}, None, None
    for name, fn in (("record-level", split_record), ("user-level", split_user), ("temporal", split_temporal)):
        print(f"\n== SPLIT: {name} ==", flush=True)
        r, p, cv, info, fitted = run_split(name, df, X, y, fn, not a.no_retune, rf_fixed)
        if rf_fixed is None:
            rf_fixed, fitted_rec = p, fitted
        results.append(r); infos[name], rfp[name], cvs[name] = info, p, cv
        print("  ", info, flush=True)
        pd.concat(results).to_csv(os.path.join(a.out, "all_results_long.csv"), index=False)
    res = pd.concat(results, ignore_index=True)

    print("\n== SENSITIVITY (record-level split) ==", flush=True)
    sens = sensitivity(df, X, y, rfp["record-level"])
    sens.to_csv(os.path.join(a.out, "table2_sensitivity.csv"), index=False)

    w = res.pivot_table(index="model", columns="split", values=["test_accuracy", "test_auc"])
    t4 = pd.DataFrame({"Record-level accuracy (%)": w[("test_accuracy", "record-level")],
                       "Record-level AUC": w[("test_auc", "record-level")],
                       "User-level accuracy (%)": w[("test_accuracy", "user-level")],
                       "User-level AUC": w[("test_auc", "user-level")],
                       "Temporal accuracy (%)": w[("test_accuracy", "temporal")],
                       "Temporal AUC": w[("test_auc", "temporal")]})
    t4.to_csv(os.path.join(a.out, "table4_splits.csv"))
    t5 = (res[res.split == "record-level"].set_index("model")[["test_brier", "test_log_loss", "test_auc", "test_accuracy"]]
          .sort_values("test_brier"))
    t5.to_csv(os.path.join(a.out, "table5_calibration.csv"))

    hp = [{"model": "Random Forest (tuned)", "search_space": json.dumps(RF_GRID),
           "final_settings": json.dumps({**rfp["record-level"], "class_weight": "balanced"}),
           "cv_accuracy_pct": cvs["record-level"]}]
    keys = {"Logistic Regression": ["penalty", "C", "solver", "max_iter"],
            "XGBoost": ["n_estimators", "max_depth", "learning_rate", "subsample", "eval_metric"],
            "CatBoost": ["iterations", "depth", "learning_rate"],
            "Multi-Layer Perceptron": ["hidden_layer_sizes", "activation", "solver", "alpha",
                                       "learning_rate_init", "max_iter"]}
    xgb_def = {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0}
    for mname, k in keys.items():
        m = fitted_rec[mname]
        prm = m.get_all_params() if mname == "CatBoost" else m.get_params()
        if mname == "XGBoost":
            prm = {kk: (xgb_def.get(kk) if prm.get(kk) is None else prm[kk]) for kk in k}
        hp.append({"model": mname, "search_space": "not tuned",
                   "final_settings": json.dumps({kk: prm.get(kk) for kk in k}, default=str)})
    pd.DataFrame(hp).to_csv(os.path.join(a.out, "table6_hyperparameters.csv"), index=False)

    s["split_info"], s["rf_params"], s["rf_cv"] = infos, rfp, cvs
    s["runtime_minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(a.out, "dataset_summary.json"), "w") as f:
        json.dump(s, f, indent=2, default=str)
    report(a, s, res, t4, t5, sens, hp)
    print(f"\nDone in {s['runtime_minutes']} min -> {os.path.join(a.out, 'summary.md')}")


def report(a, s, res, t4, t5, sens, hp):
    rec = res[res.split == "record-level"].set_index("model")
    L = ["# Summary of results\n"]
    if a.sample < 1.0:
        L.append(f"**TRIAL RUN on {a.sample:.0%} of users - do not use these numbers.**\n")
    L += ["## Sanity check vs. original Table 3 (record-level test set)\n",
          "| Model | Original accuracy (%) | This run (%) |", "|---|---|---|"]
    for m, o in {"Logistic Regression": 99.97, "Random Forest (untuned)": 94.93, "Random Forest (tuned)": 94.75,
                 "XGBoost": 97.81, "CatBoost": 99.45, "Multi-Layer Perceptron": 99.75}.items():
        L.append(f"| {m} | {o:.2f} | {rec.loc[m, 'test_accuracy']:.2f} |")
    L.append(f"\nHealthy records: {s['healthy_n']:,} ({s['healthy_pct']}%) - original 352,582 (48.2%)\n")
    rt = rec.loc["Random Forest (tuned)"]
    L.append(f"Tuned RF confusion matrix (test): TN {rt.test_tn:,}, FP {rt.test_fp:,}, FN {rt.test_fn:,}, TP {rt.test_tp:,} "
             "(original: 71,851 / 3,680 / 3,996 / 66,673)\n")
    L += ["## Dataset (Phase 1 / Phase 2)\n",
          f"- Source file: {s['source_records']:,} records, {s['source_date_range']}",
          f"- Excluded (dated 2025): {s['excluded_after_2024']:,}; analysed: {s['records']:,} records, "
          f"{s['days']} days (1 Jan 2023 - 31 Dec 2024), {s['records_per_day']} records per day",
          f"- Users: {s['users']}; records per user: mean {s['records_per_user_mean']}, "
          f"range {s['records_per_user_min']}-{s['records_per_user_max']}; distinct user-day pairs {s['user_day_pairs']:,}; "
          f"up to {s['max_records_same_user_same_day']} records for one user on one day",
          f"- workout_type recorded as 'None' (no workout): {s['workout_none']:,}; other missing: {s['other_missing'] or 'none'}; "
          f"duplicate rows: {s['duplicate_rows']}\n",
          "## Versions used for THIS run\n", ", ".join(f"{k} {v}" for k, v in s["versions_this_run"].items()),
          "\n(Original notebook environment: xgboost 2.1.3, catboost 1.2.7, numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, matplotlib 3.8.4)\n",
          "## Splits (Phase 3)\n"]
    for k, v in s["split_info"].items():
        L.append(f"- {k}: {v}")
    L += ["\n## Table 2 - sensitivity\n", sens.round(3).to_string(index=False),
          "\n## Table 4 - splits\n", t4.round(4).to_string(),
          "\n## Table 5 - calibration (record-level test set, best first)\n", t5.round(4).to_string(),
          f"\n**Lowest Brier score: {t5.index[0]}.**\n", "## Table 6 - hyperparameters\n"]
    for h in hp:
        L.append(f"- {h['model']}: {h['final_settings']}  (search: {h['search_space']})")
    for k in s["rf_params"]:
        cv = s["rf_cv"][k]
        L.append(f"- RF best params on {k} split: {s['rf_params'][k]}" + (f" (CV acc {cv:.2f}%)" if cv else " (reused)"))
    L.append(f"\nRuntime: {s['runtime_minutes']} min")
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()

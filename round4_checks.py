"""
Round-4 checks for Reviewer #9 (comments 1 and 2).

A. Calibration-specific measures (comment 2), record-level split, original full-sample setup
   (same models and data as Tables 4-5): expected calibration error (10 equal-width bins),
   Murphy decomposition of the Brier score (reliability, resolution, uncertainty) and the share of
   test predictions falling in the intermediate bins (0.1-0.9).
B. Training-only label construction (comment 1): for each split, Z-score means/SDs and the
   Min-Max range of the raw score are estimated on the training subset only and applied to the
   validation/test subsets; models are refitted and evaluated on the resulting labels.

usage: python round4_checks.py fitness_tracker_dataset.csv [--out round4_results]
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_analysis as ra  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

RF_TUNED = dict(n_estimators=100, max_depth=20, min_samples_split=5, min_samples_leaf=2,
                max_features="sqrt", bootstrap=True)  # identical on all three splits (Table 6)


def models():
    m = ra.make_models()
    m["Random Forest (tuned)"] = RandomForestClassifier(class_weight="balanced", random_state=ra.SEED,
                                                        n_jobs=-1, **RF_TUNED)
    return m


def calib(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    n, ybar = len(y), y.mean()
    ece = rel = res = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            w = m.sum() / n
            pk, ok = p[m].mean(), y[m].mean()
            ece += w * abs(pk - ok)
            rel += w * (pk - ok) ** 2
            res += w * (ok - ybar) ** 2
    mid = ((p > 0.1) & (p < 0.9)).mean()
    return {"ece": ece, "reliability": rel, "resolution": res, "uncertainty": ybar * (1 - ybar),
            "pct_pred_0.1_0.9": 100 * mid}


def train_only_label(df_enc, tr):
    """Z-score and Min-Max parameters estimated on the training rows only."""
    X = df_enc[ra.FEATURES].astype(float).copy()
    mu, sd = X.iloc[tr][ra.NUMERIC].mean(), X.iloc[tr][ra.NUMERIC].std(ddof=0)
    X[ra.NUMERIC] = (X[ra.NUMERIC] - mu) / sd
    raw = sum(w * X[c] for c, w in ra.WEIGHTS.items() if w != 0)
    lo, hi = raw.iloc[tr].min(), raw.iloc[tr].max()
    y = (((raw - lo) / (hi - lo)) >= ra.THRESHOLD).astype(int).values
    return X, y


def fit_eval(X, y, tr, te, tag, rows, out, extra=None, want_calib=False):
    for name, m in models().items():
        t = time.time()
        m.fit(X.iloc[tr], y[tr])
        r = ra.evaluate(m, X.iloc[te], y[te])
        row = {"analysis": tag, "model": name, "test_accuracy": r["accuracy"], "test_auc": r["auc"],
               "test_brier": r["brier"], "test_log_loss": r["log_loss"], "fit_seconds": round(time.time() - t)}
        if want_calib:
            row.update(calib(y[te], m.predict_proba(X.iloc[te])[:, 1]))
        row.update(extra or {})
        rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"  [{tag}] {name:<26} acc {r['accuracy']:6.2f}  AUC {r['auc']:.4f}  Brier {r['brier']:.4f}"
              + (f"  ECE {row['ece']:.4f}" if want_calib else "") + f"  ({row['fit_seconds']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="round4_results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "round4_checks.csv")
    t0 = time.time()
    df = ra.load(a.csv)
    df = df[df[ra.COL_DATE] <= ra.DATE_MAX].copy()
    df = ra.encode(df).sort_values([ra.COL_USER, ra.COL_DATE], kind="mergesort").reset_index(drop=True)
    enc = df  # same row order as reviewer_analysis.py, so the splits are identical
    X_full = ra.standardise(enc)
    y_full = ra.make_label(X_full)
    print(f"records {len(df):,}; healthy (full-sample label) {y_full.sum():,}", flush=True)
    rows = []

    # A. calibration-specific measures, original full-sample setup, record-level split
    tr, va, te, _ = ra.split_record(df)
    fit_eval(X_full, y_full, tr, te, "A: record-level, full-sample label", rows, out, want_calib=True)

    # B. training-only label construction
    summary = {}
    for split_name, splitter in (("record-level", ra.split_record), ("user-level", ra.split_user),
                                 ("temporal", ra.split_temporal)):
        tr, va, te, _ = splitter(df)
        X, y = train_only_label(enc, tr)
        diff = float(100 * (y[te] != y_full[te]).mean())
        summary[split_name] = {"test_label_differs_pct": diff, "healthy_pct_test": float(100 * y[te].mean())}
        print(f"== {split_name}: test labels differing from full-sample label: {diff:.3f}%", flush=True)
        fit_eval(X, y, tr, te, f"B: {split_name}, training-only label", rows, out,
                 extra={"test_label_differs_pct": diff})
    json.dump({"label_agreement": summary, "runtime_minutes": round((time.time() - t0) / 60, 1)},
              open(os.path.join(a.out, "round4_summary.json"), "w"), indent=2)
    print(f"Done in {(time.time()-t0)/60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()

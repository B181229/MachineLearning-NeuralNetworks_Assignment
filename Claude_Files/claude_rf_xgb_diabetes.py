#!/usr/bin/env python3
"""
MLNN Assignment 2026A - Random Forest vs XGBoost on the (messy) diabetes dataset
================================================================================
Author tool : Claude (this file is the "Claude" half of the ChatGPT-vs-Claude comparison)

What the script does (run top to bottom, everything is reproducible, SEED = 42):
  1. Load and CLEAN the raw Excel sheet (units, decimal commas, quotes, text
     tokens, mixed label spellings, impossible zeros, duplicates).
  2. EDA: class balance, missingness, distributions, boxplots, correlations.
  3. Train Random Forest and XGBoost for three train/test fractions
     (60/40, 70/30, 80/20), each with hyper-parameter tuning (stratified CV).
  4. Evaluate: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion
     matrices, ROC curves, feature importances, learning curves per boosting round.
  5. Save every figure + tables to ./outputs_claude/

Usage:
    python claude_rf_xgb_diabetes.py --data MLNN_assignment_data_2026A.xlsx
    python claude_rf_xgb_diabetes.py --data ... --n_iter 10     # quick test run

Dependencies: pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl
"""

import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe: figures are written to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score,
                             ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
sns.set_theme(style="whitegrid", context="notebook")

# --------------------------------------------------------------------------- #
# 1. DATA LOADING AND CLEANING
# --------------------------------------------------------------------------- #
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigree", "Age"]
# Physiologically impossible when equal to 0 -> really "missing".
# (Pregnancies = 0 and a pedigree/age of 0 handled separately: 0 pregnancies is valid.)
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

POSITIVE = {"1", "1.0", "positive", "pos", "yes", "true"}
NEGATIVE = {"0", "0.0", "negative", "neg", "no", "false"}


def to_number(value):
    """Convert messy cells to float.

    Handles: '115 mg/dL', '34.2 kg/m2', '74 mmHg', '0,627' (decimal comma),
    '"0.627"' (stray quotes), 'zero' -> 0.  Tokens such as '?', 'missing', ''
    become NaN (genuinely missing) - values that merely have the wrong *format*
    are RECOVERED rather than discarded.
    """
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().strip('"').strip("'").strip().lower()
    if text == "zero":
        return 0.0
    text = text.replace(",", ".")                      # decimal comma
    match = re.search(r"-?\d+(?:\.\d+)?", text)        # drop units / text
    return float(match.group()) if match else np.nan  # '?', 'missing' -> NaN


def to_label(value):
    """Map the many spellings of the target (Yes/Pos/true/1 ...) to 0/1."""
    text = str(value).strip().strip('"').lower()
    if text in POSITIVE:
        return 1
    if text in NEGATIVE:
        return 0
    return np.nan


def load_and_clean(path):
    """Return (clean dataframe, dict of cleaning statistics for the report)."""
    # The real header is on the 2nd spreadsheet row (row 1 is 'Unnamed: n').
    raw = pd.read_excel(path, header=1)
    stats = {"raw_rows": len(raw)}
    df = raw.copy()
    df.columns = FEATURES + ["Outcome"]                # tidy, consistent names

    # Count cells that were non-numeric but recoverable (for the report)
    recovered = 0
    for col in FEATURES:
        as_str = df[col].astype(str).str.strip()
        fixable = ~as_str.str.fullmatch(r"-?\d+(\.\d+)?") & df[col].notna()
        converted = df[col].map(to_number)
        recovered += int((fixable & converted.notna()).sum())
        df[col] = converted
    stats["recovered_cells_wrong_format"] = recovered

    df["Outcome"] = df["Outcome"].map(to_label)
    stats["rows_with_unreadable_label"] = int(df["Outcome"].isna().sum())
    df = df.dropna(subset=["Outcome"]).copy()          # cannot train without a label
    df["Outcome"] = df["Outcome"].astype(int)

    # Impossible zeros -> NaN (imputed later, inside the CV pipeline)
    stats["zeros_set_to_nan"] = {c: int((df[c] == 0).sum()) for c in ZERO_IS_MISSING}
    df[ZERO_IS_MISSING] = df[ZERO_IS_MISSING].replace(0, np.nan)

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    stats["duplicates_removed"] = before - len(df)
    stats["clean_rows"] = len(df)
    stats["missing_after_cleaning"] = df[FEATURES].isna().sum().to_dict()
    return df, stats


# --------------------------------------------------------------------------- #
# 2. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------------------------------- #
def run_eda(df, out):
    # (a) class balance + missingness
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    counts = df["Outcome"].value_counts().sort_index()
    bars = ax[0].bar(["Negative (0)", "Positive (1)"], counts.values,
                     color=["#4C78A8", "#E45756"])
    for b, v in zip(bars, counts.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 4, f"{v}\n({v / len(df):.1%})",
                   ha="center")
    ax[0].set(title="Class balance of the target", ylabel="Number of patients",
              ylim=(0, counts.max() * 1.2))
    miss = df[FEATURES].isna().mean().mul(100).sort_values()
    ax[1].barh(miss.index, miss.values, color="#72B7B2")
    ax[1].set(title="Missing values after cleaning\n(impossible zeros + '?'/'missing')",
              xlabel="% of rows missing")
    plt.tight_layout(); plt.savefig(out / "eda_1_class_balance_missing.png", dpi=200)
    plt.close()

    # (b) feature distributions split by class
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.histplot(data=df, x=col, hue="Outcome", kde=True, stat="density",
                     common_norm=False, palette=["#4C78A8", "#E45756"], ax=ax,
                     legend=False)
        ax.set(title=col, ylabel="Density")
    fig.legend(["Negative", "Positive"], loc="upper right")
    fig.suptitle("Feature distributions by outcome", y=1.01, fontsize=14)
    plt.tight_layout(); plt.savefig(out / "eda_2_feature_distributions.png", dpi=200,
                                     bbox_inches="tight")
    plt.close()

    # (c) correlation matrix (Spearman: robust to the skewed features)
    plt.figure(figsize=(8, 6.5))
    corr = df[FEATURES + ["Outcome"]].corr(method="spearman")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                mask=np.triu(np.ones_like(corr, dtype=bool), k=1), square=True,
                cbar_kws={"label": "Spearman correlation"})
    plt.title("Correlation matrix (Spearman)")
    plt.tight_layout(); plt.savefig(out / "eda_3_correlation_matrix.png", dpi=200)
    plt.close()

    # (d) boxplots to show outliers per class
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.ravel(), FEATURES):
        sns.boxplot(data=df, x="Outcome", y=col, palette=["#4C78A8", "#E45756"], ax=ax)
        ax.set(title=col, xlabel="Outcome (0 = negative, 1 = positive)")
    fig.suptitle("Outliers and class separation per feature", y=1.01, fontsize=14)
    plt.tight_layout(); plt.savefig(out / "eda_4_boxplots.png", dpi=200,
                                     bbox_inches="tight")
    plt.close()


# --------------------------------------------------------------------------- #
# 3. MODELS + HYPER-PARAMETER TUNING
# --------------------------------------------------------------------------- #
def make_models(scale_pos_weight):
    """Pipelines: median imputation (+ missing-indicator flags) -> classifier.
    Imputing INSIDE the pipeline means each CV fold learns its medians from its own
    training part only -> no data leakage."""
    imputer = lambda: SimpleImputer(strategy="median", add_indicator=True)
    rf = Pipeline([("imp", imputer()),
                   ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1,
                                                  class_weight="balanced"))])
    xgb = Pipeline([("imp", imputer()),
                    ("clf", XGBClassifier(random_state=SEED, n_jobs=-1,
                                          eval_metric="logloss", tree_method="hist",
                                          scale_pos_weight=scale_pos_weight))])
    rf_space = {"clf__n_estimators": [100, 200, 300, 500, 800],
                "clf__max_depth": [None, 3, 5, 8, 12],
                "clf__min_samples_split": [2, 5, 10, 20],
                "clf__min_samples_leaf": [1, 2, 4, 8],
                "clf__max_features": ["sqrt", "log2", 0.5, 0.8]}
    xgb_space = {"clf__n_estimators": [100, 200, 300, 500],
                 "clf__max_depth": [2, 3, 4, 5, 6],
                 "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                 "clf__subsample": [0.6, 0.8, 1.0],
                 "clf__colsample_bytree": [0.6, 0.8, 1.0],
                 "clf__min_child_weight": [1, 3, 5],
                 "clf__gamma": [0, 0.1, 0.5, 1],
                 "clf__reg_lambda": [0.5, 1, 5, 10]}
    return {"Random Forest": (rf, rf_space), "XGBoost": (xgb, xgb_space)}


def metrics_dict(y_true, proba, pred):
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred),
            "Recall": recall_score(y_true, pred),
            "F1": f1_score(y_true, pred),
            "ROC-AUC": roc_auc_score(y_true, proba),
            "PR-AUC": average_precision_score(y_true, proba)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="MLNN_assignment_data_2026A.xlsx")
    ap.add_argument("--out", default="outputs_claude")
    ap.add_argument("--n_iter", type=int, default=30, help="random-search iterations")
    ap.add_argument("--main_test_size", type=float, default=0.2,
                    help="split used for the detailed plots")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True, parents=True)

    # ---- data -------------------------------------------------------------- #
    df, stats = load_and_clean(args.data)
    print("Cleaning summary:\n", json.dumps(stats, indent=2))
    json.dump(stats, open(out / "cleaning_summary.json", "w"), indent=2)
    df.to_csv(out / "cleaned_dataset.csv", index=False)
    run_eda(df, out)

    X, y = df[FEATURES], df["Outcome"]
    spw = (y == 0).sum() / (y == 1).sum()   # class-imbalance weight for XGBoost
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    # ---- train/test fractions x models ------------------------------------- #
    for test_size in (0.4, 0.3, 0.2):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=SEED)
        for name, (pipe, space) in make_models(spw).items():
            # Tune on ROC-AUC (threshold-free, robust to imbalance); the other
            # metrics are reported for the held-out test set.
            search = RandomizedSearchCV(pipe, space, n_iter=args.n_iter, cv=cv,
                                        scoring="roc_auc", random_state=SEED,
                                        n_jobs=-1, refit=True)
            search.fit(X_tr, y_tr)
            # untuned baseline for the "does tuning help?" comparison
            base = make_models(spw)[name][0].fit(X_tr, y_tr)
            for tag, est in (("default", base), ("tuned", search.best_estimator_)):
                proba = est.predict_proba(X_te)[:, 1]
                pred = (proba >= 0.5).astype(int)
                rows.append({"Model": name, "Setting": tag,
                             "Train/Test": f"{int((1 - test_size) * 100)}/{int(test_size * 100)}",
                             "CV ROC-AUC (train)": search.best_score_ if tag == "tuned" else np.nan,
                             **metrics_dict(y_te, proba, pred)})
            fitted[(test_size, name)] = dict(search=search, est=search.best_estimator_,
                                             X_tr=X_tr, X_te=X_te, y_tr=y_tr, y_te=y_te)
            print(f"[{int((1 - test_size) * 100)}/{int(test_size * 100)}] {name}: "
                  f"CV AUC={search.best_score_:.3f}  best={search.best_params_}")

    results = pd.DataFrame(rows).round(4)
    results.to_csv(out / "results_all_splits.csv", index=False)
    print("\n", results.to_string(index=False))

    # tidy table of best hyper-parameters
    best_params = {f"{int((1 - ts) * 100)}/{int(ts * 100)} {m}": v["search"].best_params_
                   for (ts, m), v in fitted.items()}
    json.dump(best_params, open(out / "best_hyperparameters.json", "w"), indent=2,
              default=str)

    # ---- plot: effect of train/test fraction ------------------------------- #
    tuned = results[results.Setting == "tuned"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, metric in zip(axes, ["ROC-AUC", "F1", "Recall"]):
        sns.barplot(data=tuned, x="Train/Test", y=metric, hue="Model", ax=ax,
                    order=["60/40", "70/30", "80/20"], palette=["#4C78A8", "#F58518"])
        ax.set(title=f"Test {metric} vs train/test split", ylim=(0.4, 1.0))
        for c in ax.containers:
            ax.bar_label(c, fmt="%.3f", fontsize=8)
    plt.tight_layout(); plt.savefig(out / "split_fraction_comparison.png", dpi=200)
    plt.close()

    # ---- detailed evaluation on the main split ----------------------------- #
    ts = args.main_test_size
    rf_, xg_ = fitted[(ts, "Random Forest")], fitted[(ts, "XGBoost")]
    y_te = rf_["y_te"]

    # confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (name, f) in zip(axes, [("Random Forest", rf_), ("XGBoost", xg_)]):
        pred = f["est"].predict(f["X_te"])
        ConfusionMatrixDisplay(confusion_matrix(f["y_te"], pred),
                               display_labels=["Negative", "Positive"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{name} (tuned, {int((1 - ts) * 100)}/{int(ts * 100)} split)")
        ax.grid(False)
    plt.tight_layout(); plt.savefig(out / "confusion_matrices.png", dpi=200); plt.close()

    # ROC + precision-recall curves
    from sklearn.metrics import precision_recall_curve
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, f, c in [("Random Forest", rf_, "#4C78A8"), ("XGBoost", xg_, "#F58518")]:
        p = f["est"].predict_proba(f["X_te"])[:, 1]
        fpr, tpr, _ = roc_curve(y_te, p)
        axes[0].plot(fpr, tpr, color=c, label=f"{name} (AUC={roc_auc_score(y_te, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, p)
        axes[1].plot(rc, pr, color=c,
                     label=f"{name} (AP={average_precision_score(y_te, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(y_te.mean(), color="k", ls="--", lw=1)
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision")
    for ax in axes: ax.legend()
    plt.tight_layout(); plt.savefig(out / "roc_pr_curves.png", dpi=200); plt.close()

    # metric as a function of training progress ("epochs")
    # XGBoost: log-loss + AUC per boosting round (diagnostic refit with tuned params,
    #          the test curve is NOT used to choose anything).
    # RF     : out-of-bag error as the number of trees grows.
    xgb_est = xg_["est"]
    imp = xgb_est.named_steps["imp"]
    params = xgb_est.named_steps["clf"].get_params()
    tuned_rounds = params["n_estimators"]
    # train beyond the tuned value on purpose, to show where over-fitting starts
    params.update(n_estimators=max(tuned_rounds, 300), eval_metric=["logloss", "auc"])
    diag = XGBClassifier(**params)
    diag.fit(imp.transform(xg_["X_tr"]), xg_["y_tr"],
             eval_set=[(imp.transform(xg_["X_tr"]), xg_["y_tr"]),
                       (imp.transform(xg_["X_te"]), xg_["y_te"])], verbose=False)
    ev = diag.evals_result()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for k, lab, ls in [("validation_0", "Train", "-"), ("validation_1", "Test", "--")]:
        axes[0].plot(ev[k]["logloss"], ls, label=lab)
        axes[1].plot(ev[k]["auc"], ls, label=lab)
    axes[0].set(title="XGBoost log-loss per boosting round", xlabel="Boosting round",
                ylabel="Log-loss")
    axes[1].set(title="XGBoost AUC per boosting round", xlabel="Boosting round", ylabel="AUC")
    for ax in axes[:2]:
        ax.axvline(tuned_rounds, color="grey", ls=":", label=f"tuned n_estimators={tuned_rounds}")
        ax.legend()

    rf_params = rf_["est"].named_steps["clf"].get_params()
    rf_params.update(oob_score=True, warm_start=True, n_estimators=1, bootstrap=True,
                     class_weight="balanced")
    rf_imp = rf_["est"].named_steps["imp"]
    Xr = rf_imp.transform(rf_["X_tr"])
    rf_oob, grid = RandomForestClassifier(**rf_params), range(20, 801, 20)
    oob = []
    for n in grid:
        rf_oob.set_params(n_estimators=n).fit(Xr, rf_["y_tr"])
        oob.append(1 - rf_oob.oob_score_)
    axes[2].plot(list(grid), oob, color="#4C78A8")
    axes[2].set(title="Random Forest out-of-bag error", xlabel="Number of trees",
                ylabel="OOB error")
    plt.tight_layout(); plt.savefig(out / "training_curves.png", dpi=200); plt.close()

    # feature importance: permutation importance on the test set (same scale for both)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, f) in zip(axes, [("Random Forest", rf_), ("XGBoost", xg_)]):
        pi = permutation_importance(f["est"], f["X_te"], f["y_te"], scoring="roc_auc",
                                    n_repeats=30, random_state=SEED, n_jobs=-1)
        order = np.argsort(pi.importances_mean)
        ax.barh(np.array(FEATURES)[order], pi.importances_mean[order],
                xerr=pi.importances_std[order], color="#54A24B")
        ax.set(title=f"{name}: permutation importance", xlabel="Drop in test ROC-AUC")
    plt.tight_layout(); plt.savefig(out / "feature_importance.png", dpi=200); plt.close()

    print(f"\nDone. All figures and tables are in: {out.resolve()}")


if __name__ == "__main__":
    main()

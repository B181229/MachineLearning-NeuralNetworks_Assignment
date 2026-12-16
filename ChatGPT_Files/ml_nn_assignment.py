#!/usr/bin/env python3
"""
Machine Learning & Neural Networks assignment
Random Forest vs XGBoost for binary diabetes classification.

Run:
    pip install -r requirements.txt
    python ml_nn_assignment.py --data MLNN_assignment_data_2026A.xlsx

The script writes cleaned data, EDA figures, tuned-model evaluation figures,
metrics, and a machine-readable summary to ./outputs.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise SystemExit(
        "XGBoost is required. Install dependencies with: pip install -r requirements.txt"
    ) from exc

RANDOM_STATE = 42
TEST_FRACTIONS = (0.20, 0.30)
TARGET_CANDIDATES = ("Outcome / Target", "Outcome", "Target")
FEATURES = [
    "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
    "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
    "Diabetes_Pedigree_Func", "Age"
]
# A zero is physiologically implausible for these measurements in this dataset.
ZERO_AS_MISSING = [
    "glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
    "Insulin (mu U/ml)", "BMI"
]
MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "none", "null", "missing", "zero", "-999"}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
sns.set_theme(style="whitegrid", context="notebook")


def clean_token(value):
    """Normalize spreadsheet noise without converting genuine missing values to text."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().replace('"', "").replace("'", "")
    if s.lower() in MISSING_TOKENS:
        return np.nan
    # Unit suffixes and spaces sometimes occur in otherwise numeric cells.
    s = re.sub(r"(?i)\s*(mg/dl|mu\s*u/ml)\s*$", "", s)
    # Decimal comma is used in a small number of cells.
    if re.fullmatch(r"[-+]?\d+,\d+", s):
        s = s.replace(",", ".")
    return s


def load_and_clean(path: Path):
    """Read the workbook's first data sheet and retain all rows with a usable target."""
    raw = pd.read_excel(path, sheet_name=0, header=None, engine="openpyxl")
    # The supplied workbook has a blank first row and headers on the second row.
    header_row = next(
        (i for i in range(min(10, len(raw)))
         if "Outcome / Target" in raw.iloc[i].astype(str).values),
        None
    )
    if header_row is None:
        raise ValueError("Could not find the 'Outcome / Target' header in the workbook.")
    df = raw.iloc[header_row + 1:].copy()
    df.columns = [str(x).strip() for x in raw.iloc[header_row].tolist()]
    df = df.dropna(how="all").reset_index(drop=True)

    target_col = next((c for c in TARGET_CANDIDATES if c in df.columns), None)
    if target_col is None:
        raise ValueError(f"Target column not found. Available columns: {list(df.columns)}")

    # Map inconsistent binary labels, including numeric and text variants.
    target_map = {
        "1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1,
        "positive": 1, "pos": 1,
        "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0,
        "negative": 0, "neg": 0,
    }
    original_target = df[target_col].copy()
    normalized = original_target.map(clean_token).astype("string").str.lower()
    y = normalized.map(target_map)
    unknown = sorted(normalized[y.isna()].dropna().unique().tolist())
    if unknown:
        warnings.warn(f"Unrecognized target labels will be excluded: {unknown}")
    valid = y.notna()
    df = df.loc[valid].copy().reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    missing_features = [c for c in FEATURES if c not in df.columns]
    if missing_features:
        raise ValueError(f"Expected feature columns are missing: {missing_features}")

    X = df[FEATURES].copy()
    for col in FEATURES:
        X[col] = X[col].map(clean_token)
        X[col] = pd.to_numeric(X[col], errors="coerce")
    # Negative sentinel values are invalid for these measurements.
    for col in FEATURES:
        X.loc[X[col] < 0, col] = np.nan
    for col in ZERO_AS_MISSING:
        X.loc[X[col] == 0, col] = np.nan

    # Drop only rows with unusable labels; retain feature-incomplete rows for imputation.
    cleaned = X.copy()
    cleaned["Outcome"] = y
    audit = {
        "source_rows_after_header": int(len(raw) - header_row - 1),
        "rows_retained_with_valid_target": int(len(cleaned)),
        "rows_excluded_for_unrecognized_or_missing_target": int(len(raw) - header_row - 1 - len(cleaned)),
        "target_labels_original": {
            str(k): int(v) for k, v in original_target.map(clean_token).value_counts(dropna=False).items()
        },
        "class_counts": {str(int(k)): int(v) for k, v in y.value_counts().sort_index().items()},
        "missing_feature_cells_after_cleaning": {
            c: int(X[c].isna().sum()) for c in FEATURES
        },
        "zero_values_reclassified_as_missing": ZERO_AS_MISSING,
        "features": FEATURES,
        "target": "Outcome (0=negative, 1=positive)",
    }
    return X, y, cleaned, audit


def save_eda(X, y, outdir):
    """Create at least three labelled EDA figures."""
    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    counts = y.value_counts().sort_index()
    ax.bar(["Negative (0)", "Positive (1)"], counts.values, color="#3977a8")
    ax.set(title="Target class distribution", xlabel="Diabetes outcome", ylabel="Number of records")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / len(y):.1%})", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(outdir / "eda_01_class_balance.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, FEATURES):
        sns.histplot(data=X, x=col, bins=25, kde=True, ax=ax, color="#3977a8")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
    fig.suptitle("Input feature distributions (after invalid-value cleaning)", y=1.01)
    fig.tight_layout()
    fig.savefig(outdir / "eda_02_feature_distributions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    corr = X.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0,
                square=True, linewidths=.5, ax=ax)
    ax.set_title("Pearson correlation between input features")
    fig.tight_layout()
    fig.savefig(outdir / "eda_03_correlation_matrix.png", dpi=220)
    plt.close(fig)

    # Missingness is useful because several clinical variables contain sentinel zeros.
    miss = X.isna().mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(miss.index, miss.values * 100, color="#3977a8")
    ax.set(title="Missing or invalid values by feature", xlabel="Missing values (%)", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(outdir / "eda_04_missingness.png", dpi=220)
    plt.close(fig)


def build_search(model_name, seed):
    """Return a preprocessing + classifier pipeline and a compact tuning space."""
    prep = ColumnTransformer(
        transformers=[("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ]), FEATURES)],
        remainder="drop"
    )
    if model_name == "Random Forest":
        pipe = Pipeline([
            ("prep", prep),
            ("model", RandomForestClassifier(random_state=seed, n_jobs=-1))
        ])
        params = {
            "model__n_estimators": [300, 500, 700],
            "model__max_depth": [None, 5, 8, 12, 18],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4, 6],
            "model__max_features": ["sqrt", 0.7, 1.0],
            "model__class_weight": [None, "balanced", "balanced_subsample"],
        }
    else:
        pipe = Pipeline([
            ("prep", prep),
            ("model", XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                tree_method="hist", random_state=seed, n_jobs=-1,
                verbosity=0
            ))
        ])
        params = {
            "model__n_estimators": [250, 400, 600],
            "model__max_depth": [2, 3, 4, 5],
            "model__learning_rate": [0.02, 0.04, 0.07, 0.1],
            "model__subsample": [0.75, 0.9, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__reg_lambda": [1, 3, 8],
            "model__scale_pos_weight": [1.0, 1.5, 1.9, 2.2],
        }
    return pipe, params


def evaluate_model(model, X_test, y_test, name, split_label, outdir):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model": name,
        "split": split_label,
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_test, pred, zero_division=0)),
        "specificity": float(confusion_matrix(y_test, pred, labels=[0, 1])[0, 0] /
                             max(1, confusion_matrix(y_test, pred, labels=[0, 1])[0].sum())),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc_average_precision": float(average_precision_score(y_test, proba)),
    }
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"{name} — confusion matrix ({split_label})")
    fig.tight_layout()
    fig.savefig(outdir / f"cm_{slug(name)}_{split_label}.png", dpi=220)
    plt.close(fig)

    return metrics, pred, proba


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("MLNN_assignment_data_2026A.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--iterations", type=int, default=24,
                        help="RandomizedSearchCV candidates per model and split (default: 24).")
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f"Dataset not found: {args.data.resolve()}")

    args.output.mkdir(parents=True, exist_ok=True)
    X, y, cleaned, audit = load_and_clean(args.data)
    cleaned.to_csv(args.output / "cleaned_dataset.csv", index=False)
    (args.output / "data_audit.json").write_text(json.dumps(audit, indent=2))
    save_eda(X, y, args.output)

    logging.info("Rows retained: %d | positive class: %.1f%%",
                 len(y), 100 * y.mean())
    logging.info("Missing cells by feature: %s", audit["missing_feature_cells_after_cleaning"])

    all_metrics, best_params = [], {}
    for test_fraction in TEST_FRACTIONS:
        split_label = f"test{int(test_fraction * 100)}"
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_fraction, random_state=RANDOM_STATE, stratify=y
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        for model_name in ("Random Forest", "XGBoost"):
            logging.info("Tuning %s with %s hold-out split...", model_name, split_label)
            pipe, params = build_search(model_name, RANDOM_STATE)
            search = RandomizedSearchCV(
                estimator=pipe, param_distributions=params,
                n_iter=args.iterations, scoring="average_precision",
                cv=cv, n_jobs=-1, random_state=RANDOM_STATE,
                refit=True, verbose=0, error_score="raise"
            )
            search.fit(X_train, y_train)
            best_params[f"{slug(model_name)}_{split_label}"] = {
                "best_cv_average_precision": float(search.best_score_),
                "best_params": search.best_params_,
            }
            metrics, pred, proba = evaluate_model(
                search.best_estimator_, X_test, y_test,
                model_name, split_label, args.output
            )
            all_metrics.append(metrics)

            # Model-agnostic permutation importance, evaluated on held-out data.
            # This is more comparable across the two tree algorithms than raw impurity importance.
            perm = permutation_importance(
                search.best_estimator_, X_test, y_test, scoring="average_precision",
                n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
            )
            importance = pd.DataFrame({
                "feature": FEATURES,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }).sort_values("importance_mean", ascending=False)
            importance.to_csv(
                args.output / f"importance_{slug(model_name)}_{split_label}.csv", index=False
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=importance, x="importance_mean", y="feature", ax=ax, color="#3977a8")
            ax.set(title=f"Permutation importance — {model_name} ({split_label})",
                   xlabel="Decrease in average precision after permutation", ylabel="Feature")
            fig.tight_layout()
            fig.savefig(args.output / f"importance_{slug(model_name)}_{split_label}.png", dpi=220)
            plt.close(fig)

            # Save class-wise report for transparent error analysis.
            report = classification_report(
                y_test, pred, target_names=["Negative", "Positive"],
                output_dict=True, zero_division=0
            )
            (args.output / f"report_{slug(model_name)}_{split_label}.json").write_text(
                json.dumps(report, indent=2)
            )

            # ROC and precision-recall curves for each fitted model/split.
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            RocCurveDisplay.from_estimator(search.best_estimator_, X_test, y_test, ax=axes[0])
            axes[0].set_title(f"{model_name}: ROC ({split_label})")
            PrecisionRecallDisplay.from_estimator(
                search.best_estimator_, X_test, y_test, ax=axes[1]
            )
            axes[1].set_title(f"{model_name}: precision–recall ({split_label})")
            fig.tight_layout()
            fig.savefig(args.output / f"curves_{slug(model_name)}_{split_label}.png", dpi=220)
            plt.close(fig)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(args.output / "model_metrics.csv", index=False)
    (args.output / "tuning_results.json").write_text(json.dumps(best_params, indent=2))

    # Compact comparison plot. PR-AUC is the tuning metric; report all complementary metrics.
    plot_metrics = ["pr_auc_average_precision", "roc_auc", "f1", "recall_sensitivity", "balanced_accuracy"]
    long = metrics_df.melt(
        id_vars=["model", "split"], value_vars=plot_metrics,
        var_name="metric", value_name="score"
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=long, x="metric", y="score", hue="model", ax=ax, errorbar=None, palette="deep")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test score")
    ax.set_xlabel("")
    ax.set_title("Tuned model performance across train–test splits")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(args.output / "model_comparison.png", dpi=220)
    plt.close(fig)

    summary = {
        "dataset_audit": audit,
        "test_fractions": list(TEST_FRACTIONS),
        "primary_tuning_metric": "Average precision (area under precision-recall curve)",
        "metrics": all_metrics,
        "tuning": best_params,
        "interpretation_note": (
            "Do not declare a universal winner from a single split. Compare PR-AUC, "
            "recall/sensitivity, specificity, F1 and balanced accuracy across both "
            "hold-out fractions. The best model depends on the cost of false negatives "
            "versus false positives."
        ),
    }
    (args.output / "results_summary.json").write_text(json.dumps(summary, indent=2))
    logging.info("Finished. Figures, cleaned data and metrics are in %s", args.output.resolve())
    print("\nMODEL METRICS")
    print(metrics_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

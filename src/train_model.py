"""Train, validate chronologically, and package IPL binary win-probability models."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models import EloBaselineClassifier, SymmetricSoftEnsemble, predict_symmetric_proba
from src.preprocessing import (
    DATASET_PATH,
    ENCODER_PATH,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    MODEL_DIR,
    MODEL_PATH,
    mirror_training_data,
    prepare_data,
)


def compute_metrics(y_true: np.ndarray, p1: np.ndarray) -> dict[str, Any]:
    """Compute probabilistic and thresholded binary classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    p1 = np.clip(np.asarray(p1, dtype=float), 1e-6, 1.0 - 1e-6)
    preds = (p1 >= 0.5).astype(int)
    auc = float(roc_auc_score(y_true, p1)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "log_loss": float(log_loss(y_true, p1, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, p1)),
        "roc_auc": auc,
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
        "n_samples": int(len(y_true)),
    }


def build_candidate_models(n_rows: int) -> dict[str, Any]:
    """Build well-regularized candidate binary models scaled to dataset size."""
    min_leaf = 2 if n_rows < 200 else 10
    rf_depth = 3 if n_rows < 200 else 6
    gb_depth = 2 if n_rows < 200 else 4
    gb_iter = 60 if n_rows < 200 else 150
    candidates: dict[str, Any] = {
        "elo_baseline": EloBaselineClassifier(scale=400.0),
        "logistic_regression_c01": Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("clf", LogisticRegression(C=0.1, fit_intercept=False, max_iter=2000)),
            ]
        ),
        "logistic_regression_c05": Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("clf", LogisticRegression(C=0.5, fit_intercept=False, max_iter=2000)),
            ]
        ),
        "logistic_regression_c10": Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("clf", LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=rf_depth,
            min_samples_leaf=min_leaf,
            random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=gb_iter,
            max_depth=gb_depth,
            learning_rate=0.05,
            min_samples_leaf=max(min_leaf * 2, 4),
            l2_regularization=2.0,
            random_state=42,
        ),
    }

    # Automatically include XGBoost / LightGBM if installed in the environment.
    try:
        from xgboost import XGBClassifier

        candidates["xgboost"] = XGBClassifier(
            n_estimators=120 if n_rows < 200 else 250,
            max_depth=gb_depth,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            eval_metric="logloss",
            random_state=42,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        candidates["lightgbm"] = LGBMClassifier(
            n_estimators=120 if n_rows < 200 else 250,
            max_depth=gb_depth,
            num_leaves=max(2 ** gb_depth - 1, 3),
            learning_rate=0.04,
            min_child_samples=max(min_leaf * 2, 5),
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        )
    except ImportError:
        pass

    return candidates


def split_temporal_holdout(meta: pd.DataFrame, holdout_fraction: float = 0.2):
    """Split chronologically by season so the latest ~20% of matches stay untouched."""
    seasons = sorted(meta["season"].unique())
    if len(seasons) < 4:
        split_idx = max(1, int(len(meta) * (1.0 - holdout_fraction)))
        train_mask = np.arange(len(meta)) < split_idx
        return train_mask, ~train_mask

    holdout_n_seasons = max(1, round(len(seasons) * holdout_fraction))
    holdout_seasons = set(seasons[-holdout_n_seasons:])
    holdout_mask = meta["season"].isin(holdout_seasons).to_numpy()
    train_mask = ~holdout_mask
    return train_mask, holdout_mask


def walk_forward_season_cv(
    model: Any,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    seasons_dev: pd.Series,
    min_train_seasons: int = 4,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Expanding-window season-by-season validation with strictly mirrored training folds."""
    unique_seasons = sorted(seasons_dev.unique())
    start_idx = min(min_train_seasons, max(1, len(unique_seasons) - 2))

    oof_true: list[int] = []
    oof_probs: list[float] = []

    for val_season in unique_seasons[start_idx:]:
        train_mask = (seasons_dev < val_season).to_numpy()
        val_mask = (seasons_dev == val_season).to_numpy()
        if train_mask.sum() < 5 or val_mask.sum() == 0:
            continue

        X_tr_mir, y_tr_mir = mirror_training_data(X_dev.iloc[train_mask], y_dev.iloc[train_mask])
        X_val = X_dev.iloc[val_mask]
        y_val = y_dev.iloc[val_mask].to_numpy()

        fold_model = clone(model)
        fold_model.fit(X_tr_mir, y_tr_mir)
        p1 = predict_symmetric_proba(fold_model, X_val)

        oof_true.extend(y_val.tolist())
        oof_probs.extend(p1.tolist())

    y_arr = np.asarray(oof_true, dtype=int)
    p_arr = np.asarray(oof_probs, dtype=float)
    return compute_metrics(y_arr, p_arr), y_arr, p_arr


def extract_feature_weights(model: Any, feature_columns: list[str]) -> dict[str, float]:
    """Extract normalized absolute feature importance or linear magnitude for any model."""
    if isinstance(model, EloBaselineClassifier):
        return {col: (1.0 if col == "elo_diff" else 0.0) for col in feature_columns}
    if isinstance(model, Pipeline) and hasattr(model.named_steps.get("clf"), "coef_"):
        coefs = np.abs(model.named_steps["clf"].coef_[0])
        total = coefs.sum() or 1.0
        return {col: float(val / total) for col, val in zip(feature_columns, coefs)}
    if hasattr(model, "feature_importances_"):
        imps = np.asarray(model.feature_importances_, dtype=float)
        total = imps.sum() or 1.0
        return {col: float(val / total) for col, val in zip(feature_columns, imps)}
    if isinstance(model, SymmetricSoftEnsemble) and hasattr(model, "fitted_estimators_"):
        accum = {col: 0.0 for col in feature_columns}
        for _, est in model.fitted_estimators_:
            sub = extract_feature_weights(est, feature_columns)
            for col, val in sub.items():
                accum[col] += val / len(model.fitted_estimators_)
        return accum
    return {col: 0.0 for col in feature_columns}


def save_training_plots(comparison_df: pd.DataFrame, feature_weights: dict[str, float], best_model_name: str) -> None:
    """Save model comparison and feature importance charts."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")

    # Feature importance plot (works for any winning model type).
    fi_series = pd.Series(
        {FEATURE_LABELS.get(k, k): v for k, v in feature_weights.items()}
    ).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    fi_series.plot(kind="barh", color="#1f6feb", ax=ax)
    ax.set_title(f"Relative Feature Influence ({best_model_name})")
    ax.set_xlabel("Normalized Weight / Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)

    # Walk-forward CV log loss comparison (lower is better).
    plot_df = comparison_df.sort_values("CV Log Loss", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#1a7f37" if m == best_model_name else "#57606a" for m in plot_df["Model"]]
    ax.barh(plot_df["Model"], plot_df["CV Log Loss"], color=colors)
    ax.invert_yaxis()
    ax.axvline(np.log(2), color="#cf222e", linestyle="--", linewidth=1.2, label="Coin flip (0.693)")
    ax.set_title("Walk-Forward Season CV Log Loss (lower is better)")
    ax.set_xlabel("Log Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "model_comparison.png", dpi=200)
    plt.close(fig)


def train_and_evaluate(dataset_path: Path | str = DATASET_PATH, save_artifacts: bool = True) -> dict[str, Any]:
    """Run the full zero-leakage chronological training and packaging pipeline."""
    cleaned_df, X, y, meta, final_state = prepare_data(dataset_path, verbose=True)
    train_mask, holdout_mask = split_temporal_holdout(meta, holdout_fraction=0.2)

    X_dev, y_dev, seasons_dev = X.iloc[train_mask], y.iloc[train_mask], meta.loc[train_mask, "season"]
    X_hold, y_hold = X.iloc[holdout_mask], y.iloc[holdout_mask]
    holdout_seasons = sorted(meta.loc[holdout_mask, "season"].unique())

    print(
        f"\nChronological split: {len(X_dev)} dev matches "
        f"(seasons {int(seasons_dev.min())}-{int(seasons_dev.max())}), "
        f"{len(X_hold)} holdout matches (seasons {holdout_seasons})"
    )

    candidates = build_candidate_models(len(X_dev))
    cv_results: dict[str, dict[str, Any]] = {}
    for name, model in candidates.items():
        metrics, _, _ = walk_forward_season_cv(model, X_dev, y_dev, seasons_dev)
        cv_results[name] = metrics

    # Build a soft ensemble from top diverse model families (Elo + best LR + best tree).
    lr_names = [n for n in cv_results if n.startswith("logistic_regression")]
    best_lr = min(lr_names, key=lambda n: cv_results[n]["log_loss"])
    tree_names = [n for n in cv_results if n in {"random_forest", "hist_gradient_boosting", "xgboost", "lightgbm"}]
    best_tree = min(tree_names, key=lambda n: cv_results[n]["log_loss"])
    ensemble = SymmetricSoftEnsemble(
        estimators=[
            ("elo_baseline", clone(candidates["elo_baseline"])),
            (best_lr, clone(candidates[best_lr])),
            (best_tree, clone(candidates[best_tree])),
        ]
    )
    candidates["soft_ensemble"] = ensemble
    cv_results["soft_ensemble"], _, _ = walk_forward_season_cv(ensemble, X_dev, y_dev, seasons_dev)

    # Evaluate every candidate strictly once on the untouched chronological holdout.
    X_dev_mir, y_dev_mir = mirror_training_data(X_dev, y_dev)
    holdout_results: dict[str, dict[str, Any]] = {}
    for name, model in candidates.items():
        dev_model = clone(model)
        dev_model.fit(X_dev_mir, y_dev_mir)
        hold_probs = predict_symmetric_proba(dev_model, X_hold)
        holdout_results[name] = compute_metrics(y_hold.to_numpy(), hold_probs)

    rows = []
    for name in candidates:
        cv = cv_results[name]
        ho = holdout_results[name]
        rows.append(
            {
                "Model": name,
                "CV Log Loss": cv["log_loss"],
                "CV Brier": cv["brier"],
                "CV ROC-AUC": cv["roc_auc"],
                "CV Accuracy": cv["accuracy"],
                "Holdout Log Loss": ho["log_loss"],
                "Holdout Brier": ho["brier"],
                "Holdout ROC-AUC": ho["roc_auc"],
                "Holdout Accuracy": ho["accuracy"],
            }
        )
    comparison_df = pd.DataFrame(rows).sort_values("CV Log Loss", ascending=True).reset_index(drop=True)

    # Select strictly by walk-forward CV log loss (never peek at holdout to choose).
    best_model_name = str(comparison_df.iloc[0]["Model"])
    print("\nModel comparison (sorted by Walk-Forward CV Log Loss):")
    print(comparison_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSelected best model (by CV Log Loss): {best_model_name}")
    print("Holdout confusion matrix [rows=actual (t2,t1), cols=pred (t2,t1)]:")
    print(np.array(holdout_results[best_model_name]["confusion_matrix"]))

    # Refit selected model on ALL historical matches (mirrored) for deployment.
    X_all_mir, y_all_mir = mirror_training_data(X, y)
    final_model = clone(candidates[best_model_name])
    final_model.fit(X_all_mir, y_all_mir)

    feature_weights = extract_feature_weights(final_model, FEATURE_COLUMNS)

    all_teams = sorted(set(cleaned_df["team1"]).union(set(cleaned_df["team2"])))
    all_venues = sorted(cleaned_df["venue"].unique())
    all_cities = sorted(cleaned_df["city"].unique())
    seasons = sorted(int(s) for s in cleaned_df["season"].unique())

    bundle: dict[str, Any] = {
        "model": final_model,
        "model_name": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "state": final_state.to_dict(),
        "metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
            "dataset_path": str(Path(dataset_path)),
            "n_matches": int(len(cleaned_df)),
            "seasons": seasons,
            "min_season": int(min(seasons)),
            "max_season": int(max(seasons)),
            "teams": all_teams,
            "venues": all_venues,
            "cities": all_cities,
            "venue_city_map": dict(final_state.venue_city_map),
            "cv_samples": int(cv_results[best_model_name]["n_samples"]),
            "holdout_seasons": holdout_seasons,
            "holdout_samples": int(len(X_hold)),
            "dataset_team1_win_rate": float(y.mean()),
            "dataset_toss_win_rate": float((cleaned_df["toss_winner"] == cleaned_df["winner"]).mean()),
        },
        "metrics": {
            "comparison": comparison_df.to_dict(orient="records"),
            "cv": cv_results[best_model_name],
            "holdout": holdout_results[best_model_name],
            "feature_weights": feature_weights,
        },
    }

    if save_artifacts:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
        print(f"Saved model bundle to {MODEL_PATH}")
        if ENCODER_PATH.exists():
            ENCODER_PATH.unlink()
            print(f"Removed legacy encoder artifact {ENCODER_PATH}")
        save_training_plots(comparison_df, feature_weights, best_model_name)
        print(f"Saved plots to {MODEL_DIR / 'feature_importance.png'} and {MODEL_DIR / 'model_comparison.png'}")

    return bundle


if __name__ == "__main__":
    train_and_evaluate()

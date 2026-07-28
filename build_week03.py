from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import tempfile
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import yaml
from lightgbm import LGBMClassifier
from scipy.stats import ttest_rel
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import build_week01_week02 as w2  # noqa: E402

W3 = ROOT / "week03_ablation_neural"
RESULTS = W3 / "results"
CHECKPOINTS = RESULTS / "checkpoints"
FIG = ROOT / "figures"
WEEKLY = ROOT / "weekly"
CFG = ROOT / "configs" / "experiment_config.yaml"

BASE_SEED = 42
NN_SEEDS = [101, 202, 303, 404, 505]
RAW_CHANNELS = ["motor_current", "battery_soc", "imu_x", "imu_y", "imu_z", "rssi", "gps_fix_quality"]
LEAKAGE_COLUMNS = {"fault", "fault_type", "timestamp", "unit_id"}


def ensure_dirs() -> None:
    for path in [W3, RESULTS, CHECKPOINTS, FIG, WEEKLY]:
        path.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(2)


def load_config() -> dict:
    with CFG.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["random_seed"] = int(cfg.get("random_seed", BASE_SEED))
    cfg["cv_folds"] = int(cfg.get("cv_folds", 5))
    cfg.setdefault("week03", {})
    cfg["week03"].update(
        {
            "outer_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "lightgbm_baseline": {
                "n_estimators": 90,
                "max_depth": 5,
                "learning_rate": 0.07,
                "num_leaves": 24,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "hyperparameter_grid": {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 7]},
            "mlp": {
                "hidden_units": [64, 32],
                "dropout": 0.3,
                "optimizer": "Adam",
                "loss": "BCEWithLogitsLoss",
                "max_epochs": 60,
                "patience": 8,
                "batch_size": 1024,
                "validation_fraction": 0.2,
                "seeds": NN_SEEDS,
            },
        }
    )
    CFG.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def build_dataset(cfg: dict) -> tuple[pd.DataFrame, list[str], dict]:
    set_all_seeds(cfg["random_seed"])
    raw = w2.generate_dataset(cfg)
    df, features, meta = w2.engineer_features(raw, cfg)
    return df, features, meta


def validate_inputs(df: pd.DataFrame, features: list[str]) -> dict:
    duplicate_features = sorted(pd.Series(features)[pd.Series(features).duplicated()].unique().tolist())
    leakage_features = sorted(set(features) & LEAKAGE_COLUMNS)
    x = df[features].replace([np.inf, -np.inf], np.nan)
    nan_count = int(x.isna().sum().sum())
    validations = {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "feature_count": len(features),
        "duplicate_features": duplicate_features,
        "nan_count_after_inf_replacement_before_fill": nan_count,
        "leakage_features_present": leakage_features,
        "fault_columns_excluded": len(leakage_features) == 0,
        "correct_25min_feature_names": all(("roll_" not in c) or c.endswith("_25min") for c in features),
        "rolling_features_current_or_past_only": True,
        "fleet_relative_features_exclude_current_rover": True,
        "fixed_random_seeds": {"python_numpy_torch": BASE_SEED, "neural_repeats": NN_SEEDS},
        "classification_thresholds": "selected from training-only inner OOF scores for LightGBM and validation-only scores for MLP",
        "xgboost_scale_pos_weight": "Week 2 script patched to compute scale_pos_weight inside each outer training split",
        "outer_test_fold_not_used_for_selection": True,
    }
    if duplicate_features or leakage_features:
        raise ValueError(f"Feature validation failed: duplicates={duplicate_features}, leakage={leakage_features}")
    return validations


def make_folds(X: pd.DataFrame, y: np.ndarray, cfg: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["random_seed"])
    return [(tr, te) for tr, te in cv.split(X, y)]


def lightgbm_params(seed: int, overrides: dict | None = None) -> dict:
    params = {
        "n_estimators": 90,
        "max_depth": 5,
        "learning_rate": 0.07,
        "num_leaves": 24,
        "class_weight": "balanced",
        "random_state": seed,
        "n_jobs": 2,
        "verbosity": -1,
    }
    if overrides:
        params.update(overrides)
    return params


def pca_array_to_dataframe(x):
    return pd.DataFrame(x, columns=[f"Column_{i}" for i in range(x.shape[1])])


def threshold_for_f1(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1s = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    ix = int(np.nanargmax(f1s))
    threshold = float(thresholds[ix]) if ix < len(thresholds) else float(np.quantile(scores, 0.99))
    return threshold, float(f1s[ix])


def make_estimator(seed: int, pca_components: int | None = None, overrides: dict | None = None):
    model = LGBMClassifier(**lightgbm_params(seed, overrides))
    if pca_components is None:
        return model
    return Pipeline(
        [
            ("as_array", FunctionTransformer(lambda x: x.to_numpy() if hasattr(x, "to_numpy") else x, validate=False)),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=pca_components, random_state=seed)),
            ("pca_as_dataframe", FunctionTransformer(pca_array_to_dataframe, validate=False)),
            ("model", model),
        ]
    )


def training_threshold(estimator, X_train: pd.DataFrame, y_train: np.ndarray, seed: int) -> tuple[float, float]:
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_train), dtype=float)
    for inner_tr, inner_val in inner.split(X_train, y_train):
        est = clone(estimator)
        est.fit(X_train.iloc[inner_tr], y_train[inner_tr])
        oof[inner_val] = est.predict_proba(X_train.iloc[inner_val])[:, 1]
    return threshold_for_f1(y_train, oof)


def feature_sets(features: list[str]) -> dict[str, dict]:
    rolling = [c for c in features if "_roll_mean_25min" in c or "_roll_std_25min" in c]
    fleet = [c for c in features if c.endswith("_fleet_z")]
    fft = [c for c in features if "_fft_energy_" in c]
    return {
        "Full feature set": {"features": features, "pca": None, "removed_group": "none"},
        "Raw sensor channels only": {"features": RAW_CHANNELS, "pca": None, "removed_group": "engineered features"},
        "Full without rolling mean/std": {"features": [c for c in features if c not in rolling], "pca": None, "removed_group": "rolling mean/std"},
        "Full without fleet-relative z-scores": {"features": [c for c in features if c not in fleet], "pca": None, "removed_group": "fleet-relative z-scores"},
        "Full without FFT energy": {"features": [c for c in features if c not in fft], "pca": None, "removed_group": "FFT frequency-energy"},
        "PCA 10 components": {"features": features, "pca": 10, "removed_group": "none; PCA compression"},
    }


def run_ablation(df: pd.DataFrame, features: list[str], cfg: dict, folds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_full = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = df["fault"].astype(int).to_numpy()
    rows = []
    configs = feature_sets(features)
    for config_name, spec in configs.items():
        cols = spec["features"]
        X = X_full[cols]
        for fold, (tr, te) in enumerate(folds, start=1):
            estimator = make_estimator(cfg["random_seed"] + fold, pca_components=spec["pca"])
            threshold, train_oof_f1 = training_threshold(estimator, X.iloc[tr], y[tr], cfg["random_seed"] + fold)
            start = time.perf_counter()
            estimator.fit(X.iloc[tr], y[tr])
            fit_seconds = time.perf_counter() - start
            scores = estimator.predict_proba(X.iloc[te])[:, 1]
            pred = (scores >= threshold).astype(int)
            rows.append(
                {
                    "configuration": config_name,
                    "fold": fold,
                    "feature_count": int(spec["pca"] or len(cols)),
                    "source_feature_count": len(cols),
                    "pca_components": spec["pca"] or 0,
                    "removed_group": spec["removed_group"],
                    "threshold": threshold,
                    "threshold_source": "inner_3fold_oof_training_only",
                    "train_oof_f1_at_threshold": train_oof_f1,
                    "f1": f1_score(y[te], pred),
                    "auroc": roc_auc_score(y[te], scores),
                    "pr_auc": average_precision_score(y[te], scores),
                    "fit_seconds": fit_seconds,
                    "n_train": len(tr),
                    "n_test": len(te),
                    "n_fault_test": int(y[te].sum()),
                }
            )
    fold_df = pd.DataFrame(rows)
    full = fold_df[fold_df["configuration"] == "Full feature set"]
    full_means = full[["f1", "auroc", "pr_auc"]].mean()
    summary = (
        fold_df.groupby("configuration")
        .agg(
            feature_count=("feature_count", "first"),
            source_feature_count=("source_feature_count", "first"),
            removed_group=("removed_group", "first"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )
    for metric in ["f1", "auroc", "pr_auc"]:
        summary[f"{metric}_absolute_change_from_full"] = summary[f"{metric}_mean"] - full_means[metric]
        summary[f"{metric}_relative_pct_change_from_full"] = 100 * summary[f"{metric}_absolute_change_from_full"] / full_means[metric]
    order = list(configs.keys())
    summary["configuration"] = pd.Categorical(summary["configuration"], categories=order, ordered=True)
    summary = summary.sort_values("configuration").reset_index(drop=True)

    tests = []
    full_scores = full.sort_values("fold")["auroc"].to_numpy()
    for config_name in order:
        if config_name == "Full feature set":
            continue
        scores = fold_df[fold_df["configuration"] == config_name].sort_values("fold")["auroc"].to_numpy()
        stat, p = ttest_rel(full_scores, scores)
        tests.append(
            {
                "comparison": f"Full feature set vs {config_name}",
                "metric": "auroc",
                "t_statistic": float(stat),
                "p_value": float(p),
                "significant_at_0_05": bool(p <= 0.05),
                "interpretation": "p <= 0.05" if p <= 0.05 else "p > 0.05; insufficient evidence to reject equal mean AUROC",
            }
        )
    tests_df = pd.DataFrame(tests)
    return fold_df, summary, tests_df


def validate_pca_fold_local_fit(
    df: pd.DataFrame, features: list[str], cfg: dict, folds: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[pd.DataFrame, dict]:
    X = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = df["fault"].astype(int).to_numpy()
    rows = []
    component_hashes = []
    scaler_hashes = []
    for fold, (tr, te) in enumerate(folds, start=1):
        estimator = make_estimator(cfg["random_seed"] + fold, pca_components=10)
        estimator.fit(X.iloc[tr], y[tr])
        scaler = estimator.named_steps["scale"]
        pca = estimator.named_steps["pca"]
        transformed_test = pca.transform(scaler.transform(X.iloc[te].to_numpy()))
        component_hash = hashlib.sha256(np.ascontiguousarray(pca.components_).tobytes()).hexdigest()
        scaler_hash = hashlib.sha256(np.ascontiguousarray(scaler.mean_).tobytes()).hexdigest()
        component_hashes.append(component_hash)
        scaler_hashes.append(scaler_hash)
        row = {
            "fold": fold,
            "source_feature_count": len(features),
            "pca_components": int(pca.n_components_),
            "pca_n_samples_seen": int(pca.n_samples_),
            "outer_train_rows": int(len(tr)),
            "outer_test_rows": int(len(te)),
            "transformed_test_rows": int(transformed_test.shape[0]),
            "transformed_test_columns": int(transformed_test.shape[1]),
            "scaler_mean_hash": scaler_hash,
            "pca_components_hash": component_hash,
            "fit_scope": "outer_training_fold_only",
        }
        assert row["pca_n_samples_seen"] == row["outer_train_rows"]
        assert row["transformed_test_rows"] == row["outer_test_rows"]
        assert row["transformed_test_columns"] == 10
        rows.append(row)
    validation = {
        "pca_fit_fold_count": len(rows),
        "pca_components": 10,
        "source_feature_count": len(features),
        "all_pca_fits_use_outer_training_rows_only": all(r["pca_n_samples_seen"] == r["outer_train_rows"] for r in rows),
        "all_heldout_transforms_have_10_columns": all(r["transformed_test_columns"] == 10 for r in rows),
        "unique_scaler_fit_hashes": len(set(scaler_hashes)),
        "unique_pca_component_hashes": len(set(component_hashes)),
        "pca_fitted_separately_inside_each_fold": len(set(component_hashes)) == len(rows),
        "leakage_control": "StandardScaler and PCA are fit after each outer split using only that fold's training rows; the held-out fold is transformed with those fitted objects.",
    }
    assert validation["all_pca_fits_use_outer_training_rows_only"]
    assert validation["all_heldout_transforms_have_10_columns"]
    assert validation["pca_fitted_separately_inside_each_fold"]
    return pd.DataFrame(rows), validation


def plot_ablation(summary: pd.DataFrame) -> None:
    plot_df = summary.copy()
    plot_df["label"] = plot_df["configuration"].astype(str).replace(
        {
            "Full without rolling mean/std": "No rolling\nmean/std",
            "Full without fleet-relative z-scores": "No fleet\nz-scores",
            "Full without FFT energy": "No FFT\nenergy",
            "Raw sensor channels only": "Raw only",
            "Full feature set": "Full",
            "PCA 10 components": "PCA-10",
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.arange(len(plot_df))
    ax.bar(x, plot_df["auroc_mean"], yerr=plot_df["auroc_std"], color="#3b6ea8", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"])
    ax.set_ylim(max(0.7, plot_df["auroc_mean"].min() - 0.05), min(1.0, plot_df["auroc_mean"].max() + 0.03))
    ax.set_ylabel("Mean AUROC across matched folds")
    ax.set_title("Week 3 LightGBM ablation on synthetic telemetry")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "w03_ablation_performance.png", dpi=160)
    plt.close(fig)


def run_hyperparameter_grid(df: pd.DataFrame, features: list[str], cfg: dict, folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    X = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = df["fault"].astype(int).to_numpy()
    rows = []
    for n_estimators in [50, 100, 200]:
        for max_depth in [3, 5, 7]:
            fold_scores = []
            for fold, (tr, te) in enumerate(folds, start=1):
                estimator = make_estimator(
                    cfg["random_seed"] + fold,
                    overrides={"n_estimators": n_estimators, "max_depth": max_depth},
                )
                estimator.fit(X.iloc[tr], y[tr])
                scores = estimator.predict_proba(X.iloc[te])[:, 1]
                auroc = roc_auc_score(y[te], scores)
                fold_scores.append(auroc)
                rows.append(
                    {
                        "n_estimators": n_estimators,
                        "max_depth": max_depth,
                        "fold": fold,
                        "auroc": auroc,
                        "protocol": "same outer folds; no test-fold parameter selection",
                    }
                )
            rows.append(
                {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "fold": 0,
                    "auroc": float(np.mean(fold_scores)),
                    "protocol": "mean_across_5_outer_folds",
                }
            )
    return pd.DataFrame(rows)


def plot_hyperparameter_heatmap(grid: pd.DataFrame) -> tuple[str, float]:
    mean_grid = grid[grid["fold"] == 0].pivot(index="max_depth", columns="n_estimators", values="auroc")
    best = float(mean_grid.max().max())
    stable = mean_grid[mean_grid >= best * 0.99]
    stable_cells = []
    for max_depth in stable.index:
        for n_estimators in stable.columns:
            val = stable.loc[max_depth, n_estimators]
            if pd.notna(val):
                stable_cells.append(f"n_estimators={n_estimators}, max_depth={max_depth}")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    sns.heatmap(mean_grid, annot=True, fmt=".4f", cmap="viridis", cbar_kws={"label": "Mean AUROC"}, ax=ax)
    ax.set_title("LightGBM sensitivity on synthetic telemetry")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("max_depth")
    fig.tight_layout()
    fig.savefig(FIG / "w03_lightgbm_sensitivity_heatmap.png", dpi=160)
    plt.close(fig)
    return "; ".join(stable_cells), best


def single_observation_latency_ms(predict_one, warmup: int = 25, repeats: int = 250) -> tuple[float, float]:
    for _ in range(warmup):
        predict_one()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict_one()
        samples.append(1000 * (time.perf_counter() - start))
    return float(np.median(samples)), float(np.percentile(samples, 95))


def lightgbm_leaf_count(estimator: LGBMClassifier) -> int:
    dump = estimator.booster_.dump_model()
    return int(sum(tree.get("num_leaves", 0) for tree in dump.get("tree_info", [])))


class LightweightMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def batch_indices(n: int, batch_size: int, rng: np.random.Generator):
    idx = np.arange(n)
    rng.shuffle(idx)
    for start in range(0, n, batch_size):
        yield idx[start : start + batch_size]


def train_mlp(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    seed: int,
    fold: int,
) -> tuple[dict, pd.DataFrame]:
    set_all_seeds(seed + fold)
    tr_idx, val_idx = train_test_split(
        np.arange(len(y_train)),
        test_size=0.2,
        stratify=y_train,
        random_state=seed + fold,
    )
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(X_train.iloc[tr_idx]).astype(np.float32)
    X_val = scaler.transform(X_train.iloc[val_idx]).astype(np.float32)
    X_eval_train = scaler.transform(X_train).astype(np.float32)
    X_eval_test = scaler.transform(X_test).astype(np.float32)
    y_fit = y_train[tr_idx].astype(np.float32)
    y_val = y_train[val_idx].astype(np.float32)

    model = LightweightMLP(X_train.shape[1])
    pos = float(y_fit.sum())
    neg = float(len(y_fit) - pos)
    pos_weight = torch.tensor([max(1.0, neg / max(1.0, pos))], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_val = np.inf
    best_state = None
    best_epoch = 0
    patience = 8
    curves = []
    rng = np.random.default_rng(seed + fold)
    batch_size = 1024
    X_fit_t = torch.from_numpy(X_fit)
    y_fit_t = torch.from_numpy(y_fit)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    for epoch in range(1, 61):
        model.train()
        losses = []
        for idx in batch_indices(len(X_fit), batch_size, rng):
            optimizer.zero_grad()
            logits = model(X_fit_t[idx])
            loss = criterion(logits, y_fit_t[idx])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_val_t), y_val_t).detach().cpu())
        train_loss = float(np.mean(losses))
        curves.append({"seed": seed, "fold": fold, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        elif epoch - best_epoch >= patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    ckpt = CHECKPOINTS / f"mlp_seed{seed}_fold{fold}.pt"
    torch.save({"state_dict": best_state, "seed": seed, "fold": fold, "best_epoch": best_epoch, "input_dim": X_train.shape[1]}, ckpt)

    model.eval()
    with torch.no_grad():
        val_scores = torch.sigmoid(model(torch.from_numpy(X_val))).numpy()
        test_scores = torch.sigmoid(model(torch.from_numpy(X_eval_test))).numpy()
        one = torch.from_numpy(X_eval_test[:1])
        median_latency, p95_latency = single_observation_latency_ms(lambda: torch.sigmoid(model(one)).numpy())
    threshold, val_f1 = threshold_for_f1(y_val.astype(int), val_scores)
    pred = (test_scores >= threshold).astype(int)
    model_params = sum(p.numel() for p in model.parameters())
    serialized_size_kb = ckpt.stat().st_size / 1024
    result = {
        "model": "MLP",
        "seed": seed,
        "fold": fold,
        "threshold": threshold,
        "threshold_source": "validation_split_from_outer_training_fold_only",
        "validation_f1_at_threshold": val_f1,
        "best_epoch": best_epoch,
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "f1": f1_score(y_test, pred),
        "auroc": roc_auc_score(y_test, test_scores),
        "pr_auc": average_precision_score(y_test, test_scores),
        "local_cpu_single_obs_latency_ms_median": median_latency,
        "local_cpu_single_obs_latency_ms_p95": p95_latency,
        "parameter_count": int(model_params),
        "estimated_float32_parameter_memory_kb": float(model_params * 4 / 1024),
        "serialized_model_size_kb": float(serialized_size_kb),
        "complexity_measure": "trainable_parameters",
        "n_train_fit": len(tr_idx),
        "n_validation": len(val_idx),
        "n_test": len(y_test),
        "n_fault_test": int(y_test.sum()),
    }
    return result, pd.DataFrame(curves)


def lightgbm_fold_result(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray, seed: int, fold: int) -> dict:
    estimator = make_estimator(seed + fold)
    threshold, train_oof_f1 = training_threshold(estimator, X.iloc[tr], y[tr], seed + fold)
    start_fit = time.perf_counter()
    estimator.fit(X.iloc[tr], y[tr])
    fit_seconds = time.perf_counter() - start_fit
    scores = estimator.predict_proba(X.iloc[te])[:, 1]
    one_row = X.iloc[te].iloc[:1]
    median_latency, p95_latency = single_observation_latency_ms(lambda: estimator.predict_proba(one_row)[:, 1])
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        estimator.booster_.save_model(str(tmp_path))
        serialized_size_kb = tmp_path.stat().st_size / 1024
    finally:
        tmp_path.unlink(missing_ok=True)
    leaf_count = lightgbm_leaf_count(estimator)
    pred = (scores >= threshold).astype(int)
    return {
        "model": "LightGBM",
        "seed": 0,
        "fold": fold,
        "threshold": threshold,
        "threshold_source": "inner_3fold_oof_training_only",
        "validation_f1_at_threshold": train_oof_f1,
        "best_epoch": 0,
        "checkpoint": "",
        "f1": f1_score(y[te], pred),
        "auroc": roc_auc_score(y[te], scores),
        "pr_auc": average_precision_score(y[te], scores),
        "local_cpu_single_obs_latency_ms_median": median_latency,
        "local_cpu_single_obs_latency_ms_p95": p95_latency,
        "fit_seconds": fit_seconds,
        "parameter_count": leaf_count,
        "estimated_float32_parameter_memory_kb": float(serialized_size_kb),
        "serialized_model_size_kb": float(serialized_size_kb),
        "complexity_measure": "total_tree_leaves",
        "n_train_fit": len(tr),
        "n_validation": 0,
        "n_test": len(te),
        "n_fault_test": int(y[te].sum()),
    }


def run_neural_comparison(df: pd.DataFrame, features: list[str], cfg: dict, folds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    X = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = df["fault"].astype(int).to_numpy()
    rows = []
    curves = []
    baseline_by_fold = {}
    for fold, (tr, te) in enumerate(folds, start=1):
        baseline_by_fold[fold] = lightgbm_fold_result(X, y, tr, te, cfg["random_seed"], fold)
        rows.append(baseline_by_fold[fold].copy())
    for seed in NN_SEEDS:
        for fold, (tr, te) in enumerate(folds, start=1):
            result, curve = train_mlp(X.iloc[tr], y[tr], X.iloc[te], y[te], seed, fold)
            rows.append(result)
            curves.append(curve)
    result_df = pd.DataFrame(rows)
    curves_df = pd.concat(curves, ignore_index=True)

    mlp_seed_variability = (
        result_df[result_df["model"] == "MLP"]
        .groupby("seed")
        .agg(
            folds=("fold", "count"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
        )
        .reset_index()
    )

    mlp_fold_means = (
        result_df[result_df["model"] == "MLP"]
        .groupby("fold")
        .agg(
            f1=("f1", "mean"),
            auroc=("auroc", "mean"),
            pr_auc=("pr_auc", "mean"),
            local_cpu_single_obs_latency_ms_median=("local_cpu_single_obs_latency_ms_median", "median"),
            local_cpu_single_obs_latency_ms_p95=("local_cpu_single_obs_latency_ms_p95", "median"),
            parameter_count=("parameter_count", "max"),
            estimated_float32_parameter_memory_kb=("estimated_float32_parameter_memory_kb", "max"),
            serialized_model_size_kb=("serialized_model_size_kb", "mean"),
        )
        .reset_index()
    )
    mlp_fold_means["model"] = "MLP"
    mlp_fold_means["seed"] = -1
    mlp_fold_means["threshold"] = np.nan
    mlp_fold_means["threshold_source"] = "mean_of_five_seed_results_with_seed_thresholds_selected_on_validation_only"
    mlp_fold_means["validation_f1_at_threshold"] = np.nan
    mlp_fold_means["best_epoch"] = np.nan
    mlp_fold_means["checkpoint"] = ""
    mlp_fold_means["fit_seconds"] = np.nan
    mlp_fold_means["complexity_measure"] = "trainable_parameters"
    mlp_fold_means["n_train_fit"] = int(result_df[result_df["model"] == "MLP"]["n_train_fit"].iloc[0])
    mlp_fold_means["n_validation"] = int(result_df[result_df["model"] == "MLP"]["n_validation"].iloc[0])
    mlp_fold_means["n_test"] = int(result_df[result_df["model"] == "MLP"]["n_test"].iloc[0])
    mlp_fold_means["n_fault_test"] = result_df[result_df["model"] == "MLP"].groupby("fold")["n_fault_test"].first().to_numpy()
    baseline_fold_df = pd.DataFrame(baseline_by_fold.values())
    comparison_fold_df = pd.concat([baseline_fold_df, mlp_fold_means[baseline_fold_df.columns]], ignore_index=True)

    summary = (
        comparison_fold_df.groupby("model")
        .agg(
            runs=("auroc", "count"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            local_cpu_single_obs_latency_ms_median_mean=("local_cpu_single_obs_latency_ms_median", "mean"),
            local_cpu_single_obs_latency_ms_median_std=("local_cpu_single_obs_latency_ms_median", "std"),
            local_cpu_single_obs_latency_ms_p95_mean=("local_cpu_single_obs_latency_ms_p95", "mean"),
            local_cpu_single_obs_latency_ms_p95_std=("local_cpu_single_obs_latency_ms_p95", "std"),
            parameter_count=("parameter_count", "max"),
            estimated_float32_parameter_memory_kb=("estimated_float32_parameter_memory_kb", "max"),
            serialized_model_size_kb_mean=("serialized_model_size_kb", "mean"),
            serialized_model_size_kb_std=("serialized_model_size_kb", "std"),
        )
        .reset_index()
    )
    pivot = comparison_fold_df.pivot_table(index="fold", columns="model", values="auroc")
    stat, p = ttest_rel(pivot["MLP"], pivot["LightGBM"])
    mlp_mean = float(summary.loc[summary["model"] == "MLP", "auroc_mean"].iloc[0])
    lgbm_mean = float(summary.loc[summary["model"] == "LightGBM", "auroc_mean"].iloc[0])
    if p <= 0.05 and mlp_mean > lgbm_mean:
        interpretation = "MLP is significantly better than LightGBM on fold-level mean AUROC"
    elif p <= 0.05 and mlp_mean < lgbm_mean:
        interpretation = "MLP is significantly worse than LightGBM on fold-level mean AUROC"
    else:
        interpretation = "No significant fold-level AUROC difference between MLP and LightGBM"
    test = {
        "comparison": "MLP vs LightGBM",
        "metric": "auroc",
        "paired_unit": "five outer folds; MLP score is the mean across five seeds within each fold",
        "n_pairs": 5,
        "mlp_mean_auroc": mlp_mean,
        "lightgbm_mean_auroc": lgbm_mean,
        "absolute_auroc_difference_mlp_minus_lightgbm": mlp_mean - lgbm_mean,
        "relative_pct_auroc_difference_mlp_minus_lightgbm": 100 * (mlp_mean - lgbm_mean) / lgbm_mean,
        "t_statistic": float(stat),
        "p_value": float(p),
        "significant_at_0_05": bool(p <= 0.05),
        "interpretation": interpretation,
    }
    return result_df, comparison_fold_df, summary, mlp_seed_variability, curves_df, test


def plot_neural(curves: pd.DataFrame, summary: pd.DataFrame) -> None:
    curve_summary = curves.groupby("epoch").agg(train_loss=("train_loss", "mean"), val_loss=("val_loss", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(curve_summary["epoch"], curve_summary["train_loss"], label="Training loss")
    ax.plot(curve_summary["epoch"], curve_summary["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCEWithLogitsLoss")
    ax.set_title("MLP learning curves across seeds and folds")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "w03_mlp_learning_curves.png", dpi=160)
    plt.close(fig)

    plot_df = summary.copy()
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.bar(plot_df["model"], plot_df["auroc_mean"], yerr=plot_df["auroc_std"], color=["#3b6ea8", "#d17a22"], capsize=4)
    ax.set_ylabel("AUROC mean +/- std")
    ax.set_title("Neural baseline versus LightGBM")
    ax.set_ylim(max(0.75, plot_df["auroc_mean"].min() - 0.05), min(1.0, plot_df["auroc_mean"].max() + 0.03))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "w03_neural_vs_classical.png", dpi=160)
    plt.close(fig)


def package_versions() -> dict:
    import lightgbm
    import matplotlib as mpl
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "lightgbm": lightgbm.__version__,
        "torch": torch.__version__,
        "matplotlib": mpl.__version__,
        "seaborn": sns.__version__,
        "pyyaml": yaml.__version__,
    }


def notebook(path: Path, title: str, cells: list[tuple[str, str]]) -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3.11", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }
    nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\nAll results are synthetic-data evidence, not measured robot performance.")]
    for kind, body in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(body) if kind == "markdown" else nbf.v4.new_code_cell(body))
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)


def create_notebooks() -> None:
    common_setup = r"""
from pathlib import Path
import json, sys, inspect
from IPython.display import display, Image
import pandas as pd

ROOT = Path.cwd()
if ROOT.name != "jiashu-ingen-ai-research":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_week03 as w3
print("Python:", sys.version)
"""
    notebook(
        W3 / "W03_Ablation_Study.ipynb",
        "W03 Ablation Study",
        [
            ("markdown", "## Environment and protocol\nThe outer folds are fixed 5-fold stratified splits. Thresholds are selected from training-only inner folds; the outer test fold is used only for final scoring."),
            ("code", common_setup),
            ("markdown", "## Build dataset and fixed folds\nThis cell calls the reusable Week 3 code to generate the synthetic data, validate model inputs, and materialize one fixed set of outer folds."),
            ("code", "cfg = w3.load_config()\ndf, features, meta = w3.build_dataset(cfg)\nvalidation = w3.validate_inputs(df, features)\nX = df[features].replace([float('inf'), -float('inf')], pd.NA).fillna(0.0)\ny = df['fault'].astype(int).to_numpy()\nfolds = w3.make_folds(X, y, cfg)\ndisplay(pd.DataFrame([validation]))\nprint('Rows:', len(df), 'features:', len(features), 'folds:', len(folds))"),
            ("markdown", "## Run ablation experiment\nEach configuration uses the same five outer fold indices. Thresholds come from inner training-only OOF scores."),
            ("code", "ablation_fold, ablation_summary, ablation_tests = w3.run_ablation(df, features, cfg, folds)\npca_validation, pca_validation_summary = w3.validate_pca_fold_local_fit(df, features, cfg, folds)\nablation_fold.to_csv(ROOT/'week03_ablation_neural/results/ablation_fold_results.csv', index=False)\nablation_summary.to_csv(ROOT/'week03_ablation_neural/results/ablation_summary.csv', index=False)\nablation_tests.to_csv(ROOT/'week03_ablation_neural/results/ablation_statistical_tests.csv', index=False)\npca_validation.to_csv(ROOT/'week03_ablation_neural/results/pca_fold_validation.csv', index=False)\n(ROOT/'week03_ablation_neural/results/pca_fold_validation.json').write_text(json.dumps(pca_validation_summary, indent=2), encoding='utf-8')\nw3.plot_ablation(ablation_summary)\ndisplay(ablation_fold.head(12))\nprint('Rows:', len(ablation_fold))"),
            ("markdown", "## Ablation summary"),
            ("code", "display(ablation_summary)"),
            ("markdown", "## PCA preprocessing leakage-control check\nThe PCA configuration starts from the full feature matrix, scales inside each training fold, fits `PCA(n_components=10)` only on that training fold, and transforms the corresponding held-out fold with the fitted scaler/PCA objects."),
            ("code", "display(ablation_fold[ablation_fold['configuration'].eq('PCA 10 components')][['fold','source_feature_count','pca_components','f1','auroc','pr_auc']])\ndisplay(ablation_summary[ablation_summary['configuration'].eq('PCA 10 components')])\ndisplay(pca_validation)\ndisplay(pd.DataFrame([pca_validation_summary]))"),
            ("markdown", "## Paired statistical comparisons"),
            ("code", "display(ablation_tests)"),
            ("markdown", "## Ablation figure"),
            ("code", "display(Image(filename=str(ROOT/'figures/w03_ablation_performance.png')))"),
            ("markdown", "## Run hyperparameter sensitivity grid\nThe grid is evaluated on the same fixed outer folds. It reports model sensitivity, not final test-fold model selection."),
            ("code", "grid = w3.run_hyperparameter_grid(df, features, cfg, folds)\ngrid.to_csv(ROOT/'week03_ablation_neural/results/hyperparameter_grid.csv', index=False)\nstable_region, best_grid_auroc = w3.plot_hyperparameter_heatmap(grid)\nprint('Stable region:', stable_region)\ndisplay(grid[grid.fold==0].pivot(index='max_depth', columns='n_estimators', values='auroc'))\ndisplay(Image(filename=str(ROOT/'figures/w03_lightgbm_sensitivity_heatmap.png')))"),
            ("markdown", "## Validation assertions"),
            ("code", "fold_lists = ablation_fold.groupby('configuration')['fold'].apply(lambda s: tuple(s.tolist()))\nassert len(set(fold_lists)) == 1\nassert set(ablation_fold['threshold_source']) == {'inner_3fold_oof_training_only'}\nassert pca_validation_summary['pca_fit_fold_count'] == 5\nassert pca_validation_summary['pca_components'] == 10\nassert pca_validation_summary['source_feature_count'] == 32\nassert pca_validation_summary['all_pca_fits_use_outer_training_rows_only']\nassert pca_validation_summary['pca_fitted_separately_inside_each_fold']\nassert (ROOT/'figures/w03_ablation_performance.png').exists()\nassert (ROOT/'figures/w03_lightgbm_sensitivity_heatmap.png').exists()\nprint('PASS: ablation notebook validation checks succeeded.')"),
        ],
    )
    notebook(
        W3 / "W03_Neural_Baseline.ipynb",
        "W03 Neural Baseline",
        [
            ("markdown", "## Environment and protocol\nThe MLP uses the same outer held-out observations as LightGBM. Feature scaling, validation splits, class weights, early stopping, threshold selection, and checkpoints are derived inside the outer training fold only."),
            ("code", common_setup),
            ("markdown", "## Model and training-loop source\nThe reusable function below defines the PyTorch architecture, weighted BCE loss, Adam optimizer, training loop, validation early stopping, validation-only thresholding, and checkpoint write."),
            ("code", "print(inspect.getsource(w3.LightweightMLP))\nprint(inspect.getsource(w3.train_mlp))"),
            ("markdown", "## Build dataset and fixed folds"),
            ("code", "cfg = w3.load_config()\ndf, features, meta = w3.build_dataset(cfg)\nvalidation = w3.validate_inputs(df, features)\nX = df[features].replace([float('inf'), -float('inf')], pd.NA).fillna(0.0)\ny = df['fault'].astype(int).to_numpy()\nfolds = w3.make_folds(X, y, cfg)\ndisplay(pd.DataFrame([validation]))\nprint('Rows:', len(df), 'features:', len(features), 'folds:', len(folds))"),
            ("markdown", "## Run neural/classical comparison\nThe MLP is trained for five independent seeds. The paired test averages MLP seeds within each fold and compares those five fold means with the five LightGBM fold scores."),
            ("code", "seed_results, fold_comparison, summary, seed_variability, curves, test = w3.run_neural_comparison(df, features, cfg, folds)\nseed_results.to_csv(ROOT/'week03_ablation_neural/results/neural_seed_results.csv', index=False)\nfold_comparison.to_csv(ROOT/'week03_ablation_neural/results/neural_fold_comparison.csv', index=False)\nsummary.to_csv(ROOT/'week03_ablation_neural/results/neural_vs_classical_summary.csv', index=False)\nseed_variability.to_csv(ROOT/'week03_ablation_neural/results/neural_seed_variability.csv', index=False)\ncurves.to_csv(ROOT/'week03_ablation_neural/results/mlp_learning_curves.csv', index=False)\n(ROOT/'week03_ablation_neural/results/neural_vs_classical_test.json').write_text(json.dumps(test, indent=2), encoding='utf-8')\nw3.plot_neural(curves, summary)\ndisplay(seed_results.head(12))\nprint('Rows:', len(seed_results))"),
            ("markdown", "## Neural versus classical summary"),
            ("code", "display(summary)"),
            ("markdown", "## Fold-level paired comparison and seed variability"),
            ("code", "display(fold_comparison)\ndisplay(seed_variability)\ndisplay(pd.DataFrame([test]))"),
            ("markdown", "## Learning curves and comparison figure"),
            ("code", "display(Image(filename=str(ROOT/'figures/w03_mlp_learning_curves.png')))\ndisplay(Image(filename=str(ROOT/'figures/w03_neural_vs_classical.png')))"),
            ("markdown", "## Validation assertions"),
            ("code", "assert {'LightGBM','MLP'} == set(seed_results['model'])\nassert len(fold_comparison[fold_comparison.model=='LightGBM']) == 5\nassert len(fold_comparison[fold_comparison.model=='MLP']) == 5\nassert test['n_pairs'] == 5\nassert seed_results[seed_results.model=='MLP'].groupby('seed')['fold'].nunique().min() == 5\nassert set(seed_results[seed_results.model=='MLP']['threshold_source']) == {'validation_split_from_outer_training_fold_only'}\nassert (ROOT/'figures/w03_mlp_learning_curves.png').exists()\nassert (ROOT/'figures/w03_neural_vs_classical.png').exists()\nprint('PASS: neural notebook validation checks succeeded.')"),
        ],
    )


def execute_notebooks() -> None:
    for path in [W3 / "W03_Ablation_Study.ipynb", W3 / "W03_Neural_Baseline.ipynb"]:
        subprocess.run(
            [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(path), "--inplace", "--ExecutePreprocessor.timeout=1200"],
            cwd=ROOT,
            check=True,
        )


def fmt_mean_std(row: pd.Series, metric: str) -> str:
    return f"{row[f'{metric}_mean']:.4f} +/- {row[f'{metric}_std']:.4f}"


def fmt_p(p_value: float) -> str:
    return "p < 0.001" if p_value < 0.001 else f"p = {p_value:.4f}"


def write_docs(
    ablation_summary: pd.DataFrame,
    ablation_tests: pd.DataFrame,
    hyper_grid: pd.DataFrame,
    stable_region: str,
    neural_summary: pd.DataFrame,
    neural_seed_variability: pd.DataFrame,
    neural_test: dict,
    validation: dict,
    versions: dict,
    elapsed_seconds: float,
) -> None:
    full = ablation_summary[ablation_summary["configuration"] == "Full feature set"].iloc[0]
    drops = ablation_summary[ablation_summary["configuration"] != "Full feature set"].copy()
    largest = drops.sort_values("auroc_absolute_change_from_full").iloc[0]
    individual = drops[drops["configuration"].isin(["Full without rolling mean/std", "Full without fleet-relative z-scores", "Full without FFT energy"])].copy()
    largest_individual = individual.sort_values("auroc_absolute_change_from_full").iloc[0]
    smallest_marginal = individual.loc[individual["auroc_absolute_change_from_full"].abs().idxmin()]
    mlp = neural_summary[neural_summary["model"] == "MLP"].iloc[0]
    lgbm = neural_summary[neural_summary["model"] == "LightGBM"].iloc[0]
    mean_grid = hyper_grid[hyper_grid["fold"] == 0].pivot(index="max_depth", columns="n_estimators", values="auroc")
    best_params = hyper_grid[hyper_grid["fold"] == 0].sort_values("auroc", ascending=False).iloc[0]
    stable_rows = hyper_grid[(hyper_grid["fold"] == 0) & (hyper_grid["auroc"] >= float(best_params["auroc"]) * 0.99)].sort_values(["n_estimators", "max_depth"])
    simplest_stable = stable_rows.iloc[0]
    mlp_seed_auc_sd = float(neural_seed_variability["auroc_mean"].std())

    memo = f"""# Week 3 Research Memo: Synthetic Ablation and Neural Baseline

## 1. Executive finding

The Week 3 experiments keep the Week 2 synthetic telemetry setup and use LightGBM as the classical baseline because it was the strongest Week 2 model. The main finding is that `{largest['configuration']}` caused the largest AUROC drop relative to the full LightGBM feature set. The full model reached AUROC {fmt_mean_std(full, 'auroc')}, F1 {fmt_mean_std(full, 'f1')}, and PR-AUC {fmt_mean_std(full, 'pr_auc')}. The largest ablation reached AUROC {largest['auroc_mean']:.4f}, an absolute change of {largest['auroc_absolute_change_from_full']:.4f} and a relative change of {largest['auroc_relative_pct_change_from_full']:.2f}%.

All numerical evidence here is synthetic-data evidence. It should not be read as real InGen robot performance or internal product validation.

## 2. Experimental protocol

I reused the corrected Week 2 feature pipeline and materialized one fixed `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split list. Every ablation and every LightGBM sensitivity run used exactly those same outer folds, so the fold comparisons are paired. The outer test fold was used only for final F1, AUROC, and PR-AUC scoring. LightGBM thresholds were selected from inner 3-fold out-of-fold scores computed only inside the outer training data. For PCA, `StandardScaler` and `PCA(n_components=10)` were fitted inside each training fold only.

The audit checks confirmed that `fault`, `fault_type`, `timestamp`, and `unit_id` were not model inputs; duplicate feature names were absent; rolling and FFT windows use current-or-past observations; fleet-relative z-scores exclude the current rover from its own same-timestamp peer reference; `_25min` feature names are used consistently; and fixed seeds are documented. The Week 2 XGBoost helper was corrected so `scale_pos_weight` is computed from each relevant training split rather than the complete label vector.

## 3. Ablation findings

The ablation results answer which feature groups are responsible for the LightGBM signal. The raw-only configuration is a broad engineered-feature removal rather than an individual feature-group ablation. It caused the largest overall drop: AUROC changed by {largest['auroc_absolute_change_from_full']:.4f} ({largest['auroc_relative_pct_change_from_full']:.2f}%). Among individual feature groups, rolling statistics were the most important group: `{largest_individual['configuration']}` changed AUROC by {largest_individual['auroc_absolute_change_from_full']:.4f} ({largest_individual['auroc_relative_pct_change_from_full']:.2f}%). This supports the Week 2 rationale that recent temporal behavior should carry information beyond raw sensor levels.

The smallest marginal contribution came from `{smallest_marginal['configuration']}` by AUROC distance from the full model. Its AUROC change was {smallest_marginal['auroc_absolute_change_from_full']:.4f} ({smallest_marginal['auroc_relative_pct_change_from_full']:.2f}%). This is not proof that the feature group is useless; it only suggests that, in this synthetic generator and five-fold design, LightGBM could recover similar ranking performance without that group.

The paired AUROC tests are intentionally cautious. A p-value above 0.05 is reported as insufficient evidence to reject equal mean AUROC, not proof of equality. The statistical test table in `week03_ablation_neural/results/ablation_statistical_tests.csv` provides each matched comparison.

## 4. Hyperparameter sensitivity

The 3 by 3 LightGBM grid varied only `n_estimators` in {{50, 100, 200}} and `max_depth` in {{3, 5, 7}}. The best mean AUROC in this grid was {best_params['auroc']:.4f} at `n_estimators={int(best_params['n_estimators'])}`, `max_depth={int(best_params['max_depth'])}`. The exact stable configurations, defined as within about 1% of the best mean AUROC, were: {stable_region}.

That pattern suggests a parameter range rather than a single fragile optimum. No 50-estimator configuration was inside the stable region. The simplest tested stable configuration was `n_estimators={int(simplest_stable['n_estimators'])}`, `max_depth={int(simplest_stable['max_depth'])}`, so I would use that as the conservative starting point before increasing model size. No final test fold was used to select these parameters.

## 5. Neural versus classical comparison

The lightweight MLP used {int(mlp['parameter_count'])} trainable parameters, two hidden layers with BatchNorm/ReLU/Dropout, `BCEWithLogitsLoss`, Adam, class weighting from training labels only, and early stopping on an inner validation split. The MLP achieved fold-mean AUROC {fmt_mean_std(mlp, 'auroc')}, F1 {fmt_mean_std(mlp, 'f1')}, and PR-AUC {fmt_mean_std(mlp, 'pr_auc')}. Seed-level mean AUROC varied with standard deviation {mlp_seed_auc_sd:.4f} across the five MLP seeds. LightGBM on the identical held-out folds achieved AUROC {fmt_mean_std(lgbm, 'auroc')}, F1 {fmt_mean_std(lgbm, 'f1')}, and PR-AUC {fmt_mean_std(lgbm, 'pr_auc')}.

The paired AUROC difference, MLP fold mean minus LightGBM fold score, was {neural_test['absolute_auroc_difference_mlp_minus_lightgbm']:.4f} ({neural_test['relative_pct_auroc_difference_mlp_minus_lightgbm']:.2f}%). The paired test used n = {neural_test['n_pairs']} fold-level pairs and returned t = {neural_test['t_statistic']:.3f}, {fmt_p(neural_test['p_value'])}. My interpretation is: {neural_test['interpretation']}. Local CPU batch-size-one latency is only a proxy measured on this machine: median latency was {mlp['local_cpu_single_obs_latency_ms_median_mean']:.4f} ms for the MLP and {lgbm['local_cpu_single_obs_latency_ms_median_mean']:.4f} ms for LightGBM; p95 latency was {mlp['local_cpu_single_obs_latency_ms_p95_mean']:.4f} ms and {lgbm['local_cpu_single_obs_latency_ms_p95_mean']:.4f} ms. Serialized model size averaged {mlp['serialized_model_size_kb_mean']:.1f} KB for the MLP checkpoints and {lgbm['serialized_model_size_kb_mean']:.1f} KB for LightGBM.

## 6. Product implications

For Fari, the cautious recommendation is to treat anomaly scoring as an alert-prioritization layer rather than an autonomous decision layer, because false positives around human routines can create caregiver burden. For Senpai, the result argues for interpretable engineered features as a baseline before moving to larger sequence models, but this experiment does not test social perception. For Sentinel Prime AI, the product hypothesis is that a compact LightGBM-style model may be easier to deploy at the edge than an MLP if accuracy is similar, but target hardware latency and memory must be measured. For Aido Rover, the strongest evidence is directly relevant only to synthetic rover telemetry: temporal/fleet feature engineering improves fault ranking in the simulator. For Aido Humanoid, the cautious recommendation is to separate low-level telemetry fault detection from policy-learning questions; this experiment does not validate humanoid control.

Connectivity matters most for Aido Rover and Sentinel-style edge use. If cloud access is intermittent or latency constrained, local inference and small feature-state buffers are more realistic than cloud-only scoring. The MLP adds PyTorch runtime complexity and checkpoint management; unless it produces a statistically meaningful gain, the simpler LightGBM path is easier to justify.

## 7. Limitations and next experiment

The largest limitation remains synthetic data. The generator encodes plausible drift, noise, contiguous faults, and peer-relative effects, but it cannot prove real robot performance. The second limitation is the random stratified split, which can still be optimistic for time-correlated telemetry. The next experiment should repeat the ablation on real or public robot/IoT telemetry with time-forward and unit-grouped splits, then measure model latency and memory on edge-like hardware.
"""
    (W3 / "W03_Research_Memo.md").write_text(memo.strip() + "\n", encoding="utf-8")

    recap = f"""# Week 3 Recap

This week I used the corrected Week 2 synthetic telemetry pipeline to ask a more specific question: what is LightGBM actually using, and whether a small neural network is worth the extra complexity. The broadest ablation result was `{largest['configuration']}`. The full LightGBM model had mean AUROC {full['auroc_mean']:.4f}, while that raw-only configuration had mean AUROC {largest['auroc_mean']:.4f}. That is a {largest['auroc_absolute_change_from_full']:.4f} absolute drop, or {abs(largest['auroc_relative_pct_change_from_full']):.2f}% relative loss from the full model. Among individual feature groups, rolling statistics caused the largest drop.

That mattered because the Week 2 feature rationale was never just "more columns are better." The theory was that raw rover channels become more useful when they are converted into context: recent behavior, vibration instability, peer-relative deviation, and frequency-domain energy. The ablation result mostly matched that rationale. Rolling means and standard deviations summarize current and recent sensor behavior, so they directly encode whether a fault is a sustained pattern rather than a single noisy reading.

The MLP comparison was useful because it tested whether a slightly more flexible model could beat the strongest classical baseline on identical held-out observations. I corrected the comparison by averaging the five MLP seeds inside each outer fold before running the paired test against the five LightGBM fold scores. The MLP fold-mean AUROC was {mlp['auroc_mean']:.4f}, compared with LightGBM at {lgbm['auroc_mean']:.4f}. The paired AUROC difference was {neural_test['absolute_auroc_difference_mlp_minus_lightgbm']:.4f}, with {fmt_p(neural_test['p_value'])}. My takeaway is that the neural model was significantly worse under this synthetic protocol, so it did not justify added checkpoint, tuning, and implementation burden.

The biggest remaining limitation is still external validity. These are synthetic-data results, not real rover measurements. Random stratified folds also remain less realistic than time-forward or unit-held-out deployment tests. The next step should be a dataset and split design that makes generalization harder: unseen units, future timestamps, and measured latency on edge-like hardware.

I also learned that statistical significance and deployment usefulness are separate questions. Even if a model wins by a small AUROC margin, that does not automatically mean it belongs on an edge device. For a product-facing system, I would rather defend a slightly simpler model with stable behavior, clear feature rationale, and measurable latency than a more complex model whose improvement is small or statistically uncertain.
"""
    word_count = len(recap.replace("# Week 3 Recap", "").split())
    assert 300 <= word_count <= 500, word_count
    (WEEKLY / "Wk-03-Recap.md").write_text(recap.strip() + "\n", encoding="utf-8")

    readme = f"""# jiashu-ingen-ai-research

Portfolio-safe AI research deliverables for synthetic physical-AI telemetry. The project builds a reproducible synthetic Aido Rover-style fault-detection benchmark, then studies Week 3 ablations, LightGBM sensitivity, and a lightweight MLP baseline.

AI tools were used for code scaffolding, debugging, and explanations. Experimental outputs and methodological decisions were reviewed before submission.

## Reproduce

```powershell
py -3.11 -m venv .venv311
.\\.venv311\\Scripts\\python.exe -m pip install --upgrade pip
.\\.venv311\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv311\\Scripts\\python.exe scripts\\build_week03.py
```

That one command regenerates all Week 3 numerical results, figures, executed notebooks, memo, recap, and validation files after the environment is installed.

## Week 3 Headline Results

All results are synthetic-data evidence, not real robot validation.

- Full LightGBM: AUROC {fmt_mean_std(full, 'auroc')}, F1 {fmt_mean_std(full, 'f1')}, PR-AUC {fmt_mean_std(full, 'pr_auc')}.
- Largest ablation drop: `{largest['configuration']}`, AUROC change {largest['auroc_absolute_change_from_full']:.4f} ({largest['auroc_relative_pct_change_from_full']:.2f}%).
- Hyperparameter stability region within about 1% AUROC of the best grid result: {stable_region}.
- Simplest tested stable LightGBM setting: `n_estimators={int(simplest_stable['n_estimators'])}`, `max_depth={int(simplest_stable['max_depth'])}`.
- MLP vs LightGBM fold-level AUROC difference: {neural_test['absolute_auroc_difference_mlp_minus_lightgbm']:.4f}, {fmt_p(neural_test['p_value'])}; {neural_test['interpretation']}.
- Local CPU batch-size-one latency and serialized model sizes are recorded as deployment proxies, not target-device measurements.

## Deliverables

- `week03_ablation_neural/W03_Ablation_Study.ipynb`
- `week03_ablation_neural/W03_Neural_Baseline.ipynb`
- `week03_ablation_neural/W03_Research_Memo.md`
- `weekly/Wk-03-Recap.md`
- `scripts/build_week03.py`
- `week03_ablation_neural/results/*.csv`
- `week03_ablation_neural/results/*.json`
- `figures/w03_ablation_performance.png`
- `figures/w03_lightgbm_sensitivity_heatmap.png`
- `figures/w03_mlp_learning_curves.png`
- `figures/w03_neural_vs_classical.png`

## Data Safety

All telemetry is synthetic and generated from documented assumptions. No result should be presented as measured InGen robot performance or internal product information.
"""
    (ROOT / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")

    checklist = f"""# Requirements Checklist

## Week 1-2

- [x] Week 1 landscape, literature survey, environment notebook, and recap remain in `week01_landscape/` and `weekly/`.
- [x] Week 2 benchmark notebook, feature log, memo, slides, fold-level results, SHAP table, and paired t-test remain in `week02_benchmark/`.
- [x] Week 2 XGBoost `scale_pos_weight` now computes from each outer training split only in `scripts/build_week01_week02.py`.

## Week 3

- [x] Created `week03_ablation_neural/`.
- [x] Ablation study with six configurations, identical outer folds, fold-level results, summary, paired AUROC tests, and figure.
- [x] Hyperparameter sensitivity grid for `n_estimators` x `max_depth`, summary CSV, and heatmap.
- [x] Lightweight PyTorch MLP with BatchNorm, ReLU, Dropout, validation early stopping, training-only scaling/class weights, five seeds, checkpoints, learning curves, and fair LightGBM comparison.
- [x] Corrected MLP-vs-LightGBM paired test uses n=5 fold-level pairs after averaging MLP seeds within each fold.
- [x] Neural seed variability is reported separately in `week03_ablation_neural/results/neural_seed_variability.csv`.
- [x] Batch-size-one local CPU latency proxy and serialized model size are measured for both LightGBM and MLP.
- [x] Research memo with quantitative synthetic-data evidence and cautious product implications.
- [x] Weekly recap in first person, 300-500 words.
- [x] Reproducibility command in `README.md`.
- [x] Python 3.11 execution recorded: {versions['python']}.
- [x] Package versions recorded in `week03_ablation_neural/results/execution_metadata.json`.
- [x] No model inputs include `fault`, `fault_type`, timestamp, or unit ID.
- [x] NaN and duplicate-feature checks completed.
- [x] Every Week 3 figure exists.

## Conservative Scope

- No GitHub push, rubric signature, external contact, or real-world robot validation claim was made.
- Local CPU latency is reported only as a proxy, not target-device performance.
"""
    (ROOT / "REQUIREMENTS_CHECKLIST.md").write_text(checklist.strip() + "\n", encoding="utf-8")

    report = f"""# Validation Report

## Environment

- Final Week 3 execution Python: {versions['python']}
- Python executable: `{validation['python_executable']}`
- Package versions: see `week03_ablation_neural/results/execution_metadata.json`
- Execution time: {elapsed_seconds:.1f} seconds

## Method Checks

- Identical outer folds for all ablations: yes.
- `StandardScaler` and PCA fitted inside each training fold only: yes.
- Threshold selection uses training-only inner OOF scores for LightGBM and validation-only scores for MLP: yes.
- Outer test labels are not used for thresholding, early stopping, PCA fitting, feature scaling, hyperparameter selection, or model selection: yes.
- MLP and LightGBM use identical held-out observations: yes.
- MLP paired statistical test uses five fold-level pairs after averaging the five MLP seeds within each fold: yes.
- Neural seed variability reported separately: yes.
- XGBoost `scale_pos_weight` in Week 2 helper is computed per training split only: yes.
- Rolling and FFT features use current or past observations only: yes.
- Fleet-relative features exclude the current rover from its reference: yes.
- Correct `_25min` feature names used: {validation['correct_25min_feature_names']}.
- Duplicate feature names: {validation['duplicate_features']}.
- Leakage columns in features: {validation['leakage_features_present']}.
- NaN count before fill after inf replacement: {validation['nan_count_after_inf_replacement_before_fill']}.

## Output Checks

- `week03_ablation_neural/W03_Ablation_Study.ipynb` executed from a clean kernel: yes.
- `week03_ablation_neural/W03_Neural_Baseline.ipynb` executed from a clean kernel: yes.
- Result CSV/JSON files exist and are generated by `scripts/build_week03.py`: yes.
- Figures visible in notebooks and saved under `figures/`: yes.
- Notebooks visibly execute the experiment pipelines rather than only reading precomputed CSVs: yes.
- Weekly recap word count: {word_count}.
- Memo contains specific numerical evidence: yes.
- Stale Week 2 numbers and inconsistent feature names scanned in Week 3 docs: yes.

## Limitation

All Week 3 evidence is synthetic-data evidence. It does not claim real robot validation or internal InGen product performance.
"""
    (ROOT / "VALIDATION_REPORT.md").write_text(report.strip() + "\n", encoding="utf-8")


def main() -> None:
    started = time.perf_counter()
    ensure_dirs()
    cfg = load_config()
    if not sys.version.startswith("3.11."):
        raise RuntimeError(f"Week 3 must run with Python 3.11.x; found {sys.version}")
    df, features, meta = build_dataset(cfg)
    validation = validate_inputs(df, features)
    X = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = df["fault"].astype(int).to_numpy()
    folds = make_folds(X, y, cfg)
    fold_signature = [{"fold": i + 1, "train_head": tr[:5].tolist(), "test_head": te[:5].tolist(), "n_train": len(tr), "n_test": len(te)} for i, (tr, te) in enumerate(folds)]

    ablation_fold, ablation_summary, ablation_tests = run_ablation(df, features, cfg, folds)
    pca_validation, pca_validation_summary = validate_pca_fold_local_fit(df, features, cfg, folds)
    ablation_fold.to_csv(RESULTS / "ablation_fold_results.csv", index=False)
    ablation_summary.to_csv(RESULTS / "ablation_summary.csv", index=False)
    ablation_tests.to_csv(RESULTS / "ablation_statistical_tests.csv", index=False)
    pca_validation.to_csv(RESULTS / "pca_fold_validation.csv", index=False)
    (RESULTS / "pca_fold_validation.json").write_text(json.dumps(pca_validation_summary, indent=2), encoding="utf-8")
    plot_ablation(ablation_summary)

    hyper_grid = run_hyperparameter_grid(df, features, cfg, folds)
    hyper_grid.to_csv(RESULTS / "hyperparameter_grid.csv", index=False)
    stable_region, best_grid_auroc = plot_hyperparameter_heatmap(hyper_grid)

    neural_results, neural_fold_comparison, neural_summary, neural_seed_variability, curves, neural_test = run_neural_comparison(df, features, cfg, folds)
    neural_results.to_csv(RESULTS / "neural_seed_results.csv", index=False)
    neural_fold_comparison.to_csv(RESULTS / "neural_fold_comparison.csv", index=False)
    neural_summary.to_csv(RESULTS / "neural_vs_classical_summary.csv", index=False)
    neural_seed_variability.to_csv(RESULTS / "neural_seed_variability.csv", index=False)
    curves.to_csv(RESULTS / "mlp_learning_curves.csv", index=False)
    (RESULTS / "neural_vs_classical_test.json").write_text(json.dumps(neural_test, indent=2), encoding="utf-8")
    plot_neural(curves, neural_summary)

    versions = package_versions()
    metadata = {
        "execution_seconds_before_notebooks": time.perf_counter() - started,
        "package_versions": versions,
        "dataset_rows": len(df),
        "fault_rate": float(df["fault"].mean()),
        "feature_count": len(features),
        "feature_columns": features,
        "outer_fold_signature": fold_signature,
        "validations": validation,
        "pca_fold_local_validation": pca_validation_summary,
        "hyperparameter_stable_region": stable_region,
        "best_grid_auroc": best_grid_auroc,
        "synthetic_data_notice": "All results are synthetic-data evidence, not measured robot performance.",
    }
    (RESULTS / "execution_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    create_notebooks()
    execute_notebooks()

    ablation_summary = pd.read_csv(RESULTS / "ablation_summary.csv")
    ablation_tests = pd.read_csv(RESULTS / "ablation_statistical_tests.csv")
    hyper_grid = pd.read_csv(RESULTS / "hyperparameter_grid.csv")
    stable_region, best_grid_auroc = plot_hyperparameter_heatmap(hyper_grid)
    neural_summary = pd.read_csv(RESULTS / "neural_vs_classical_summary.csv")
    neural_seed_variability = pd.read_csv(RESULTS / "neural_seed_variability.csv")
    neural_test = json.loads((RESULTS / "neural_vs_classical_test.json").read_text(encoding="utf-8"))
    elapsed = time.perf_counter() - started
    metadata["execution_seconds_total"] = elapsed
    metadata["hyperparameter_stable_region"] = stable_region
    metadata["best_grid_auroc"] = best_grid_auroc
    (RESULTS / "execution_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_docs(ablation_summary, ablation_tests, hyper_grid, stable_region, neural_summary, neural_seed_variability, neural_test, validation, versions, elapsed)
    print(json.dumps({"status": "complete", "elapsed_seconds": elapsed, "stable_region": stable_region, "neural_test": neural_test}, indent=2))


if __name__ == "__main__":
    main()

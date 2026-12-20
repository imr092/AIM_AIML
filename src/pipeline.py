"""End-to-end config-driven ML pipeline runner."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np

from src.data_loader import PROJECT_ROOT, build_data_dictionary, load_config, load_raw_data
from src.evaluate import build_ground_truth, plot_model_comparison
from src.explainability import run_explainability
from src.fairness import run_fairness_audit_and_mitigation
from src.feature_selection import run_feature_selection_and_dr
from src.features import FEATURE_COLUMNS, fit_historical_state, generate_candidate_dataset
from src.models import train_and_evaluate_all_models
from src.preprocessing import clean_transactions, generate_eda_figures, split_temporal_windows


def run_pipeline(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Execute the full reproducible ML lifecycle from raw data to saved artifacts and figures."""
    t0 = time.time()
    config = load_config(config_path)
    seed = int(config["project"]["random_seed"])
    np.random.seed(seed)

    models_dir = PROJECT_ROOT / "models"
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading and cleaning raw UCI Online Retail dataset...")
    raw_df = load_raw_data(config)
    cleaned_df, cleaning_stats = clean_transactions(
        raw_df, outlier_quantile=float(config["preprocessing"]["outlier_quantile_cap"])
    )
    cleaned_df.to_csv(PROJECT_ROOT / config["data"]["cleaned_csv"], index=False)
    build_data_dictionary(raw_df, cleaned_df, save_path=models_dir / "data_dictionary.json")
    eda_figs = generate_eda_figures(cleaned_df, config, figures_dir)

    print("[2/7] Creating strict zero-leakage temporal windows & fitting historical states...")
    windows = split_temporal_windows(
        cleaned_df,
        train_hist_end=config["preprocessing"]["train_hist_end"],
        train_target_end=config["preprocessing"]["train_target_end"],
        test_hist_end=config["preprocessing"]["test_hist_end"],
        test_target_end=config["preprocessing"]["test_target_end"],
    )

    train_state = fit_historical_state(
        windows["train_hist"],
        cutoff_date=config["preprocessing"]["train_hist_end"],
        svd_components=int(config["candidates"]["svd_components"]),
        tfidf_max_features=int(config["candidates"]["tfidf_max_features"]),
        long_tail_percentile=float(config["evaluation"]["long_tail_percentile"]),
        random_seed=seed,
    )
    test_state = fit_historical_state(
        windows["test_hist"],
        cutoff_date=config["preprocessing"]["test_hist_end"],
        svd_components=int(config["candidates"]["svd_components"]),
        tfidf_max_features=int(config["candidates"]["tfidf_max_features"]),
        long_tail_percentile=float(config["evaluation"]["long_tail_percentile"]),
        random_seed=seed,
    )

    pool_size = int(config["candidates"]["pool_size"])
    train_users = sorted(set(windows["train_target"]["CustomerID"].unique()) & set(train_state.user_to_idx.keys()))
    test_users = sorted(set(windows["test_target"]["CustomerID"].unique()) & set(test_state.user_to_idx.keys()))

    print(f"[3/7] Generating leak-free candidate pools (train_users={len(train_users)}, test_users={len(test_users)}, M={pool_size})...")
    train_cand_df = generate_candidate_dataset(train_state, train_users, windows["train_target"], pool_size=pool_size)
    test_cand_df = generate_candidate_dataset(test_state, test_users, windows["test_target"], pool_size=pool_size)
    test_gt = build_ground_truth(windows["test_target"])

    split_stats = {
        "train_hist_rows": int(len(windows["train_hist"])),
        "train_hist_users": int(len(train_state.user_ids)),
        "train_hist_items": int(len(train_state.item_ids)),
        "train_target_rows": int(len(windows["train_target"])),
        "train_overlap_users": int(len(train_users)),
        "train_candidate_pairs": int(len(train_cand_df)),
        "train_positive_pairs": int(train_cand_df["y"].sum()),
        "train_positive_rate_pct": round(100.0 * float(train_cand_df["y"].mean()), 2),
        "test_hist_rows": int(len(windows["test_hist"])),
        "test_hist_users": int(len(test_state.user_ids)),
        "test_hist_items": int(len(test_state.item_ids)),
        "test_target_rows": int(len(windows["test_target"])),
        "test_overlap_users": int(len(test_users)),
        "test_candidate_pairs": int(len(test_cand_df)),
        "test_positive_pairs": int(test_cand_df["y"].sum()),
        "test_positive_rate_pct": round(100.0 * float(test_cand_df["y"].mean()), 2),
    }

    print("[4/7] Running Feature Selection (Filter + Embedded), PCA, and t-SNE...")
    fs_results = run_feature_selection_and_dr(
        train_cand_df, test_state.user_features, figures_dir, random_seed=seed
    )

    print("[5/7] Training and evaluating 9 models (4 baselines + 5 supervised hybrid re-rankers)...")
    top_k = int(config["evaluation"]["top_k"])
    model_results = train_and_evaluate_all_models(
        train_cand_df=train_cand_df,
        test_cand_df=test_cand_df,
        test_ground_truth=test_gt,
        test_state=test_state,
        models_dir=models_dir,
        k=top_k,
        random_seed=seed,
    )
    comp_figs = plot_model_comparison(
        ranking_results=model_results["ranking_summary"],
        supervised_probs=model_results["supervised_probs"],
        y_test=test_cand_df["y"].to_numpy(dtype=np.int32),
        figures_dir=figures_dir,
        k=top_k,
    )

    best_name = model_results["best_model_name"]
    best_model = model_results["best_model"]
    best_probs = model_results["supervised_probs"][best_name]
    print(f"      Best model selected: {best_name} (NDCG@{top_k}={model_results['ranking_summary'][best_name][f'ndcg@{top_k}']})")

    print("[6/7] Running SHAP, LIME, and PDP/ICE Explainability...")
    explain_results = run_explainability(
        best_model=best_model,
        best_model_name=best_name,
        train_cand_df=train_cand_df,
        test_cand_df=test_cand_df,
        test_probs=best_probs,
        figures_dir=figures_dir,
        shap_sample_size=int(config["explainability"]["shap_sample_size"]),
        lime_bg_size=int(config["explainability"]["lime_background_size"]),
        pdp_sample_size=int(config["explainability"]["pdp_sample_size"]),
        random_seed=seed,
    )

    print("[7/7] Running Bias & Fairness Audit and Post-Processing Mitigations...")
    fairness_results = run_fairness_audit_and_mitigation(
        test_cand_df=test_cand_df,
        best_probs=best_probs,
        test_ground_truth=test_gt,
        all_catalog_items=set(test_state.item_ids.tolist()),
        long_tail_items=test_state.long_tail_items,
        figures_dir=figures_dir,
        debias_alpha=float(config["fairness"]["debias_alpha"]),
        k=top_k,
    )

    serving_artifact = {
        "best_model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "state": test_state,
        "debias_alpha": float(config["fairness"]["debias_alpha"]),
        "pool_size": pool_size,
    }
    joblib.dump(serving_artifact, models_dir / "serving_state.joblib")

    elapsed = round(time.time() - t0, 2)
    metrics_summary = {
        "best_model_name": best_name,
        "cleaning_stats": cleaning_stats,
        "split_stats": split_stats,
        "feature_selection": fs_results,
        "ranking_summary": model_results["ranking_summary"],
        "classification_summary": model_results["classification_summary"],
        "overfitting_audit": model_results["overfitting_audit"],
        "explainability": explain_results,
        "figures": {
            **eda_figs,
            **fs_results["figures"],
            **comp_figs,
            **explain_results["figures"],
            "fairness_audit_mitigation": fairness_results["figure"],
        },
        "runtime_seconds": elapsed,
    }

    with open(models_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    with open(models_dir / "fairness_report.json", "w", encoding="utf-8") as f:
        json.dump(fairness_results, f, indent=2)

    exp_log = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "config": config,
        "best_model_name": best_name,
        "best_ndcg_at_10": model_results["ranking_summary"][best_name][f"ndcg@{top_k}"],
        "best_roc_auc": model_results["classification_summary"][best_name]["roc_auc"],
        "runtime_seconds": elapsed,
    }
    with open(models_dir / "experiment_log.json", "w", encoding="utf-8") as f:
        json.dump(exp_log, f, indent=2)

    print(f"Pipeline completed cleanly in {elapsed:.1f}s!")
    return metrics_summary


if __name__ == "__main__":
    run_pipeline()

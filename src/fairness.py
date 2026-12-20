"""Bias detection, fairness auditing, and real post-processing mitigations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import evaluate_ranking
from src.preprocessing import PALETTE, set_plot_style


def compute_group_fairness_metrics(
    df: pd.DataFrame,
    group_col: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    per_user_ranking: Dict[int, Dict[str, float]],
) -> Dict[str, Any]:
    """Compute selection rate, TPR, FPR, DPD, DIR, EOD, and per-group NDCG@10 / Recall@10."""
    groups = sorted(df[group_col].astype(str).unique().tolist())
    group_stats: Dict[str, Dict[str, float]] = {}

    for g in groups:
        mask = (df[group_col].astype(str) == g).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        sel_rate = float(np.mean(yp)) if len(yp) > 0 else 0.0
        pos_mask = yt == 1
        neg_mask = yt == 0
        tpr = float(np.mean(yp[pos_mask])) if pos_mask.sum() > 0 else 0.0
        fpr = float(np.mean(yp[neg_mask])) if neg_mask.sum() > 0 else 0.0

        # User-level ranking metrics for users in this group
        uids = df.loc[mask, "CustomerID"].unique()
        ndcgs = [per_user_ranking[int(u)]["ndcg_at_k"] for u in uids if int(u) in per_user_ranking]
        recalls = [per_user_ranking[int(u)]["recall_at_k"] for u in uids if int(u) in per_user_ranking]

        group_stats[g] = {
            "n_pairs": int(mask.sum()),
            "n_users": int(len(uids)),
            "positive_rate_true": round(float(np.mean(yt)), 4),
            "selection_rate": round(sel_rate, 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "ndcg@10": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
            "recall@10": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        }

    sel_rates = [v["selection_rate"] for v in group_stats.values()]
    tprs = [v["tpr"] for v in group_stats.values()]
    fprs = [v["fpr"] for v in group_stats.values()]

    dpd = float(max(sel_rates) - min(sel_rates)) if sel_rates else 0.0
    dir_ratio = float(min(sel_rates) / max(sel_rates)) if max(sel_rates) > 0 else 1.0
    eod = float(max(max(tprs) - min(tprs), max(fprs) - min(fprs))) if tprs else 0.0

    return {
        "groups": group_stats,
        "demographic_parity_diff": round(dpd, 4),
        "disparate_impact_ratio": round(dir_ratio, 4),
        "equalized_odds_diff": round(eod, 4),
    }


def calibrate_group_thresholds(
    df: pd.DataFrame,
    probs: np.ndarray,
    group_col: str,
    target_rate: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Mitigation 1: Group-aware threshold calibration.
    Chooses a per-group probability threshold so each group's selection rate aligns with target_rate,
    directly reducing Demographic Parity Difference and improving Disparate Impact Ratio toward >= 0.80.
    """
    preds = np.zeros(len(probs), dtype=np.int32)
    thresholds: Dict[str, float] = {}
    q = float(np.clip(1.0 - target_rate, 0.01, 0.99))

    for g in sorted(df[group_col].astype(str).unique().tolist()):
        mask = (df[group_col].astype(str) == g).to_numpy()
        g_probs = probs[mask]
        th = float(np.quantile(g_probs, q))
        thresholds[g] = round(th, 4)
        preds[mask] = (g_probs >= th).astype(np.int32)
    return preds, thresholds


def popularity_debiased_scores(
    df: pd.DataFrame,
    probs: np.ndarray,
    alpha: float = 0.35,
) -> np.ndarray:
    """
    Mitigation 2: Popularity-debiased post-processing re-ranking.
    Adjusts raw predicted probability by inverse item popularity power:
        score_debiased = p_hat / ((item_popularity_score + 0.10) ** alpha)
    Boosts relevant long-tail catalog exposure while preserving ranking quality.
    """
    pop = df["ui_popularity_score"].to_numpy(dtype=np.float64)
    return probs / np.power(pop + 0.10, alpha)


def run_fairness_audit_and_mitigation(
    test_cand_df: pd.DataFrame,
    best_probs: np.ndarray,
    test_ground_truth: Dict[int, Set[str]],
    all_catalog_items: Set[str],
    long_tail_items: Set[str],
    figures_dir: Path,
    debias_alpha: float = 0.35,
    k: int = 10,
) -> Dict[str, Any]:
    """Audit bias across 4 sensitive dimensions and measure Before vs After mitigations."""
    set_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = test_cand_df.copy()
    df["geo_group"] = np.where(df["user_is_uk"] == 1, "UK", "International")
    df["item_pop_group"] = np.where(df["item_is_long_tail"] == 1, "Long-Tail (Bottom 80%)", "Head (Top 20%)")

    y_true = df["y"].to_numpy(dtype=np.int32)
    # Global baseline threshold matching top-10% selection rate (top-10 out of 100 candidates)
    global_target_rate = 0.10
    global_th = float(np.quantile(best_probs, 1.0 - global_target_rate))
    y_pred_before = (best_probs >= global_th).astype(np.int32)

    # Ranking evaluation BEFORE mitigation
    rk_before = evaluate_ranking(df, best_probs, test_ground_truth, all_catalog_items, long_tail_items, k=k)

    # Audit BEFORE mitigation across all 4 dimensions
    before_audit = {
        "geographic_market": compute_group_fairness_metrics(df, "geo_group", y_true, y_pred_before, rk_before["per_user"]),
        "spending_tier": compute_group_fairness_metrics(df, "user_spend_tier", y_true, y_pred_before, rk_before["per_user"]),
        "user_tenure": compute_group_fairness_metrics(df, "user_tenure_group", y_true, y_pred_before, rk_before["per_user"]),
        "item_popularity": compute_group_fairness_metrics(df, "item_pop_group", y_true, y_pred_before, rk_before["per_user"]),
    }

    # --- Mitigation 1: Group-Aware Threshold Calibration (Spend Tier + Geo + Tenure) ---
    y_pred_spend_cal, spend_ths = calibrate_group_thresholds(df, best_probs, "user_spend_tier", global_target_rate)
    y_pred_geo_cal, geo_ths = calibrate_group_thresholds(df, best_probs, "geo_group", global_target_rate)
    y_pred_tenure_cal, tenure_ths = calibrate_group_thresholds(df, best_probs, "user_tenure_group", global_target_rate)

    # --- Mitigation 2: Popularity-Debiased Post-Processing Re-Ranking ---
    debiased_scores = popularity_debiased_scores(df, best_probs, alpha=debias_alpha)
    rk_after_debias = evaluate_ranking(df, debiased_scores, test_ground_truth, all_catalog_items, long_tail_items, k=k)
    debias_th = float(np.quantile(debiased_scores, 1.0 - global_target_rate))
    y_pred_debias = (debiased_scores >= debias_th).astype(np.int32)

    after_audit = {
        "geographic_market": compute_group_fairness_metrics(df, "geo_group", y_true, y_pred_geo_cal, rk_after_debias["per_user"]),
        "spending_tier": compute_group_fairness_metrics(df, "user_spend_tier", y_true, y_pred_spend_cal, rk_after_debias["per_user"]),
        "user_tenure": compute_group_fairness_metrics(df, "user_tenure_group", y_true, y_pred_tenure_cal, rk_after_debias["per_user"]),
        "item_popularity": compute_group_fairness_metrics(df, "item_pop_group", y_true, y_pred_debias, rk_after_debias["per_user"]),
    }

    # --- Figure 10: Before vs After Fairness Mitigation ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    dims = ["Geographic\n(UK vs Intl)", "Spend Tier\n(Low/Mid/High)", "User Tenure\n(New vs Repeat)", "Item Exposure\n(Head vs Tail)"]
    dim_keys = ["geographic_market", "spending_tier", "user_tenure", "item_popularity"]
    dir_before = [before_audit[dk]["disparate_impact_ratio"] for dk in dim_keys]
    dir_after = [after_audit[dk]["disparate_impact_ratio"] for dk in dim_keys]

    x = np.arange(len(dims))
    w = 0.35
    axes[0].bar(x - w / 2, dir_before, width=w, color=PALETTE["coral"], alpha=0.88, label="Before Mitigation")
    axes[0].bar(x + w / 2, dir_after, width=w, color=PALETTE["teal"], alpha=0.90, label="After Mitigation")
    axes[0].axhline(0.80, color=PALETTE["navy"], linestyle="--", linewidth=1.6, label="80% Rule Fairness Target (0.80)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dims, fontsize=8.8)
    axes[0].set_ylabel("Disparate Impact Ratio (Min / Max Selection Rate)")
    axes[0].set_ylim(0, 1.32)
    axes[0].set_title("Disparate Impact Ratio: Before vs. After Mitigation")
    axes[0].legend(loc="upper right", fontsize=8.3)
    for i, (b, a) in enumerate(zip(dir_before, dir_after)):
        axes[0].text(i - w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8, color=PALETTE["coral"], fontweight="bold")
        axes[0].text(i + w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8, color=PALETTE["teal"], fontweight="bold")

    # Right panel: Accuracy vs Beyond-Accuracy Trade-off (Popularity Debiasing)
    trade_labels = ["NDCG@10", "Recall@10", "Catalog\nCoverage@10", "Long-Tail\nShare@10"]
    t_before = [
        rk_before[f"ndcg@{k}"],
        rk_before[f"recall@{k}"],
        rk_before[f"catalog_coverage@{k}"],
        rk_before[f"long_tail_share@{k}"],
    ]
    t_after = [
        rk_after_debias[f"ndcg@{k}"],
        rk_after_debias[f"recall@{k}"],
        rk_after_debias[f"catalog_coverage@{k}"],
        rk_after_debias[f"long_tail_share@{k}"],
    ]
    xt = np.arange(len(trade_labels))
    axes[1].bar(xt - w / 2, t_before, width=w, color=PALETTE["navy"], alpha=0.88, label="Baseline Best Model")
    axes[1].bar(xt + w / 2, t_after, width=w, color=PALETTE["amber"], alpha=0.90, label=f"Popularity-Debiased (α={debias_alpha})")
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels(trade_labels, fontsize=9)
    axes[1].set_ylabel("Metric Value (0–1)")
    axes[1].set_ylim(0, max(max(t_before), max(t_after)) * 1.25)
    axes[1].set_title("Accuracy vs. Diversity Trade-off (Popularity Debiasing)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    for i, (b, a) in enumerate(zip(t_before, t_after)):
        axes[1].text(i - w / 2, b + 0.01, f"{b:.3f}", ha="center", fontsize=8, color=PALETTE["navy"], fontweight="bold")
        axes[1].text(i + w / 2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8, color="#B45309", fontweight="bold")

    fig.tight_layout()
    fig10_path = figures_dir / "10_fairness_audit_mitigation.png"
    fig.savefig(fig10_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "global_threshold": round(global_th, 4),
        "debias_alpha": debias_alpha,
        "calibrated_thresholds": {
            "geographic_market": geo_ths,
            "spending_tier": spend_ths,
            "user_tenure": tenure_ths,
        },
        "ranking_before": {kk: vv for kk, vv in rk_before.items() if kk != "per_user"},
        "ranking_after_debiasing": {kk: vv for kk, vv in rk_after_debias.items() if kk != "per_user"},
        "before_mitigation": before_audit,
        "after_mitigation": after_audit,
        "figure": str(fig10_path),
    }

"""Ranking and classification evaluation metrics + comparison visualisations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.preprocessing import PALETTE, set_plot_style


def build_ground_truth(target_df: pd.DataFrame) -> Dict[int, Set[str]]:
    """Map each CustomerID to their set of true purchased StockCodes in the target window."""
    gt: Dict[int, Set[str]] = {}
    for uid, grp in target_df.groupby("CustomerID"):
        gt[int(uid)] = set(grp["StockCode"].astype(str).unique())
    return gt


def evaluate_ranking(
    cand_df: pd.DataFrame,
    scores: np.ndarray,
    ground_truth: Dict[int, Set[str]],
    all_catalog_items: Set[str],
    long_tail_items: Set[str],
    k: int = 10,
) -> Dict[str, Any]:
    """Compute Top-K ranking & beyond-accuracy metrics against full ground-truth future purchases."""
    df = cand_df[["CustomerID", "StockCode"]].copy()
    df["score"] = scores
    df = df.sort_values(["CustomerID", "score"], ascending=[True, False])

    precisions, recalls, ndcgs, aps, hits = [], [], [], [], []
    recommended_items: Set[str] = set()
    total_recs = 0
    long_tail_recs = 0
    per_user_metrics: Dict[int, Dict[str, float]] = {}

    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    for uid, grp in df.groupby("CustomerID", sort=False):
        uid_int = int(uid)
        true_set = ground_truth.get(uid_int)
        if not true_set:
            continue
        top_items = grp["StockCode"].iloc[:k].tolist()
        recommended_items.update(top_items)
        total_recs += len(top_items)
        long_tail_recs += sum(1 for it in top_items if it in long_tail_items)

        rel = np.array([1.0 if it in true_set else 0.0 for it in top_items], dtype=np.float64)
        n_rel = rel.sum()

        p_at_k = n_rel / k
        r_at_k = n_rel / len(true_set)
        hit = 1.0 if n_rel > 0 else 0.0

        dcg = float(np.sum(rel * discounts[: len(rel)]))
        ideal_n = min(k, len(true_set))
        idcg = float(np.sum(discounts[:ideal_n]))
        ndcg = dcg / idcg if idcg > 0 else 0.0

        # AP@K
        if n_rel > 0:
            cum_rel = np.cumsum(rel)
            prec_at_i = cum_rel / np.arange(1, len(rel) + 1)
            ap = float(np.sum(prec_at_i * rel) / min(k, len(true_set)))
        else:
            ap = 0.0

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        ndcgs.append(ndcg)
        aps.append(ap)
        hits.append(hit)
        per_user_metrics[uid_int] = {
            "precision_at_k": p_at_k,
            "recall_at_k": r_at_k,
            "ndcg_at_k": ndcg,
            "hit_at_k": hit,
        }

    return {
        f"precision@{k}": round(float(np.mean(precisions)), 4),
        f"recall@{k}": round(float(np.mean(recalls)), 4),
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4),
        f"map@{k}": round(float(np.mean(aps)), 4),
        f"hit_rate@{k}": round(float(np.mean(hits)), 4),
        f"catalog_coverage@{k}": round(len(recommended_items) / max(1, len(all_catalog_items)), 4),
        f"long_tail_share@{k}": round(long_tail_recs / max(1, total_recs), 4),
        "n_eval_users": len(precisions),
        "per_user": per_user_metrics,
    }


def evaluate_classification(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1 (at optimal/given threshold), and Log-Loss."""
    y_prob_clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    roc_auc = float(roc_auc_score(y_true, y_prob_clipped))
    pr_auc = float(average_precision_score(y_true, y_prob_clipped))
    ll = float(log_loss(y_true, y_prob_clipped))

    # Also compute F1 at prevalence-calibrated threshold (or 0.30) and standard 0.5
    preds = (y_prob_clipped >= threshold).astype(int)
    f1 = float(f1_score(y_true, preds, zero_division=0))

    # Optimal F1 threshold on PR curve
    prec_c, rec_c, th_c = precision_recall_curve(y_true, y_prob_clipped)
    f1_arr = 2 * prec_c[:-1] * rec_c[:-1] / (prec_c[:-1] + rec_c[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_arr)) if len(f1_arr) > 0 else 0
    best_f1 = float(f1_arr[best_idx]) if len(f1_arr) > 0 else f1
    best_th = float(th_c[best_idx]) if len(th_c) > 0 else threshold

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1_at_0.5": round(f1, 4),
        "f1_optimal": round(best_f1, 4),
        "optimal_threshold": round(best_th, 4),
        "log_loss": round(ll, 4),
    }


def plot_model_comparison(
    ranking_results: Dict[str, Dict[str, Any]],
    supervised_probs: Dict[str, np.ndarray],
    y_test: np.ndarray,
    figures_dir: Path,
    k: int = 10,
) -> Dict[str, str]:
    """Generate Figure 05 (Ranking Comparison) and Figure 06 (ROC & PR Curves)."""
    set_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 05: Grouped Bar Chart of Ranking Metrics ---
    models = list(ranking_results.keys())
    # Sort by NDCG@K ascending for clean visual hierarchy
    models.sort(key=lambda m: ranking_results[m][f"ndcg@{k}"])

    p_vals = [ranking_results[m][f"precision@{k}"] for m in models]
    r_vals = [ranking_results[m][f"recall@{k}"] for m in models]
    n_vals = [ranking_results[m][f"ndcg@{k}"] for m in models]
    h_vals = [ranking_results[m][f"hit_rate@{k}"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    y_pos = np.arange(len(models))
    h = 0.25
    axes[0].barh(y_pos + h, n_vals, height=h, color=PALETTE["navy"], label=f"NDCG@{k}")
    axes[0].barh(y_pos, p_vals, height=h, color=PALETTE["teal"], label=f"Precision@{k}")
    axes[0].barh(y_pos - h, r_vals, height=h, color=PALETTE["amber"], label=f"Recall@{k}")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(models, fontsize=9)
    axes[0].set_xlabel("Score (0–1)")
    axes[0].set_title(f"Top-{k} Ranking Accuracy: Baselines vs. Hybrid Re-Rankers")
    axes[0].legend(loc="lower right", fontsize=8.8)
    for i, v in enumerate(n_vals):
        axes[0].text(v + 0.004, i + h, f"{v:.3f}", va="center", fontsize=8, color=PALETTE["navy"], fontweight="bold")

    bars_hr = axes[1].barh(y_pos, h_vals, height=0.55, color=PALETTE["teal"], alpha=0.88)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(models))
    axes[1].set_xlabel(f"Hit Rate@{k} (Share of Users with >=1 Relevant Hit)")
    axes[1].set_title(f"User-Level Hit Rate@{k}")
    axes[1].set_xlim(0, min(1.05, max(h_vals) * 1.15))
    for i, v in enumerate(h_vals):
        axes[1].text(v + 0.008, i, f"{v*100:.1f}%", va="center", fontsize=8.5, color="#0F172A", fontweight="bold")

    fig.tight_layout()
    fig5_path = figures_dir / "05_model_comparison_ranking.png"
    fig.savefig(fig5_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 06: ROC and Precision-Recall Curves (Supervised Models) ---
    colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["teal"], PALETTE["coral"], PALETTE["navy"]]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=300)

    for idx, (name, probs) in enumerate(supervised_probs.items()):
        c = colors[idx % len(colors)]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_a = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, color=c, linewidth=2.0, label=f"{name} (AUC = {roc_a:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_a = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, color=c, linewidth=2.0, label=f"{name} (AP = {pr_a:.4f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Random (AUC = 0.50)")
    axes[0].set_title("ROC Curves — Supervised Re-Ranking Models")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    baseline_prevalence = float(np.mean(y_test))
    axes[1].axhline(baseline_prevalence, linestyle="--", color="#94A3B8", linewidth=1.2,
                    label=f"Base Rate ({baseline_prevalence:.3f})")
    axes[1].set_title("Precision-Recall Curves — Supervised Re-Ranking Models")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig6_path = figures_dir / "06_roc_pr_curves.png"
    fig.savefig(fig6_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "model_comparison_ranking": str(fig5_path),
        "roc_pr_curves": str(fig6_path),
    }

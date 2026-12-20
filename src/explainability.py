"""Model explainability: SHAP (global + waterfall), LIME (local), and PDP + ICE plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import PartialDependenceDisplay

from src.features import FEATURE_COLUMNS
from src.preprocessing import PALETTE, set_plot_style


def run_explainability(
    best_model: Any,
    best_model_name: str,
    train_cand_df: pd.DataFrame,
    test_cand_df: pd.DataFrame,
    test_probs: np.ndarray,
    figures_dir: Path,
    shap_sample_size: int = 2000,
    lime_bg_size: int = 1000,
    pdp_sample_size: int = 1500,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Generate SHAP summary, SHAP waterfall, LIME local explanation, and PDP + ICE plots."""
    set_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_seed)

    X_train_full = train_cand_df[FEATURE_COLUMNS].fillna(0.0)
    X_test_full = test_cand_df[FEATURE_COLUMNS].fillna(0.0)

    # Sample for SHAP
    n_shap = min(shap_sample_size, len(X_test_full))
    shap_idx = rng.choice(len(X_test_full), size=n_shap, replace=False)
    X_shap = X_test_full.iloc[shap_idx].reset_index(drop=True)

    explainer = shap.TreeExplainer(best_model)
    shap_vals_raw = explainer.shap_values(X_shap)
    # Handle binary class list vs 2D array across shap/lightgbm/xgboost versions
    if isinstance(shap_vals_raw, list):
        shap_vals = np.asarray(shap_vals_raw[1])
        base_val = float(explainer.expected_value[1])
    elif np.ndim(shap_vals_raw) == 3:
        shap_vals = np.asarray(shap_vals_raw[:, :, 1])
        ev = explainer.expected_value
        base_val = float(ev[1] if np.ndim(ev) > 0 else ev)
    else:
        shap_vals = np.asarray(shap_vals_raw)
        ev = explainer.expected_value
        base_val = float(ev[0] if np.ndim(ev) > 0 else ev)

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_rank_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # --- Figure 07: SHAP Beeswarm Summary ---
    plt.figure(figsize=(10.2, 6.4), dpi=300)
    shap.summary_plot(shap_vals, X_shap, max_display=15, show=False)
    plt.title(f"SHAP Global Feature Attribution ({best_model_name}, n={n_shap})", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    fig7_path = figures_dir / "07_shap_summary.png"
    plt.savefig(fig7_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Pick a high-confidence true-positive test recommendation for local explanation
    y_test = test_cand_df["y"].to_numpy()
    pos_mask = (y_test == 1) & (test_probs >= np.quantile(test_probs[y_test == 1], 0.85))
    pos_indices = np.where(pos_mask)[0]
    local_global_idx = int(pos_indices[0]) if len(pos_indices) > 0 else int(np.argmax(test_probs))
    local_row = test_cand_df.iloc[local_global_idx]
    local_X = X_test_full.iloc[[local_global_idx]]

    local_sv_raw = explainer.shap_values(local_X)
    if isinstance(local_sv_raw, list):
        local_sv = np.asarray(local_sv_raw[1])[0]
    elif np.ndim(local_sv_raw) == 3:
        local_sv = np.asarray(local_sv_raw[0, :, 1])
    else:
        local_sv = np.asarray(local_sv_raw)[0]

    # --- Figure 08: SHAP Local Waterfall ---
    exp = shap.Explanation(
        values=local_sv,
        base_values=base_val,
        data=local_X.iloc[0].to_numpy(),
        feature_names=FEATURE_COLUMNS,
    )
    plt.figure(figsize=(9.8, 5.6), dpi=300)
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(
        f"SHAP Local Waterfall: Customer {int(local_row['CustomerID'])} -> Item {local_row['StockCode']} "
        f"(P={test_probs[local_global_idx]:.3f}, True y={int(local_row['y'])})",
        fontsize=10.5, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    fig8_path = figures_dir / "08_shap_waterfall_and_lime.png"
    plt.savefig(fig8_path, dpi=300, bbox_inches="tight")
    plt.close()

    # --- Figure 08b: LIME Local Explanation (separate clean figure) ---
    bg_idx = rng.choice(len(X_train_full), size=min(lime_bg_size, len(X_train_full)), replace=False)
    lime_explainer = LimeTabularExplainer(
        training_data=X_train_full.iloc[bg_idx].to_numpy(dtype=np.float64),
        feature_names=FEATURE_COLUMNS,
        class_names=["Not Purchased", "Purchased"],
        mode="classification",
        random_state=random_seed,
    )
    lime_exp = lime_explainer.explain_instance(
        data_row=local_X.iloc[0].to_numpy(dtype=np.float64),
        predict_fn=lambda arr: best_model.predict_proba(pd.DataFrame(arr, columns=FEATURE_COLUMNS)),
        num_features=10,
    )
    lime_list = lime_exp.as_list()
    lime_feats = [x[0] for x in reversed(lime_list)]
    lime_weights = [x[1] for x in reversed(lime_list)]
    lime_colors = [PALETTE["teal"] if w >= 0 else PALETTE["coral"] for w in lime_weights]

    fig, ax = plt.subplots(figsize=(9.8, 5.0), dpi=300)
    ax.barh(range(len(lime_feats)), lime_weights, color=lime_colors, alpha=0.9)
    ax.set_yticks(range(len(lime_feats)))
    ax.set_yticklabels(lime_feats, fontsize=8.8)
    ax.axvline(0, color="#334155", linewidth=1.0)
    ax.set_xlabel("LIME Local Surrogate Weight (Contribution to Purchase Probability)")
    ax.set_title(
        f"LIME Local Explanation: Customer {int(local_row['CustomerID'])} -> Item {local_row['StockCode']} "
        f"(Predicted P={test_probs[local_global_idx]:.3f})"
    )
    fig.tight_layout()
    fig8b_path = figures_dir / "08b_lime_explanation.png"
    fig.savefig(fig8b_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 09: PDP + ICE Plots for Top 2 Continuous Features ---
    # Pick top 2 continuous features from SHAP ranking (avoid binary flags)
    binary_cols = {"user_is_uk", "item_is_long_tail", "user_spend_tier_code"}
    top_cont = [f for f in shap_rank_df["feature"].tolist() if f not in binary_cols][:2]

    pdp_idx = rng.choice(len(X_test_full), size=min(pdp_sample_size, len(X_test_full)), replace=False)
    X_pdp = X_test_full.iloc[pdp_idx].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)
    PartialDependenceDisplay.from_estimator(
        best_model,
        X_pdp,
        features=top_cont,
        kind="both",
        subsample=80,
        random_state=random_seed,
        ax=axes,
        ice_lines_kw={"color": PALETTE["slate"], "alpha": 0.16, "linewidth": 0.7},
        pd_line_kw={"color": PALETTE["navy"], "linewidth": 2.6, "label": "Average PDP"},
    )
    for ax, fname in zip(axes, top_cont):
        ax.set_title(f"PDP & ICE: {fname}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Predicted Purchase Probability")
    fig.suptitle(f"Partial Dependence (PDP) & Individual Conditional Expectation (ICE) — {best_model_name}",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig9_path = figures_dir / "09_pdp_ice_plots.png"
    fig.savefig(fig9_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "model_explained": best_model_name,
        "shap_sample_size": int(n_shap),
        "pdp_sample_size": int(len(X_pdp)),
        "top_10_shap_features": shap_rank_df.head(10).round(4).to_dict(orient="records"),
        "pdp_features": top_cont,
        "local_example": {
            "customer_id": int(local_row["CustomerID"]),
            "stock_code": str(local_row["StockCode"]),
            "predicted_prob": round(float(test_probs[local_global_idx]), 4),
            "true_label": int(local_row["y"]),
            "lime_top_weights": [{"rule": k, "weight": round(float(v), 4)} for k, v in lime_list[:6]],
        },
        "figures": {
            "shap_summary": str(fig7_path),
            "shap_waterfall": str(fig8_path),
            "lime_explanation": str(fig8b_path),
            "pdp_ice_plots": str(fig9_path),
        },
    }

"""Feature selection (Filter + Embedded), PCA, and t-SNE customer segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS
from src.preprocessing import PALETTE, set_plot_style


def run_feature_selection_and_dr(
    train_df: pd.DataFrame,
    user_features_df: pd.DataFrame,
    figures_dir: Path,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Run Filter (Mutual Information) & Embedded (L1 Logistic + RF Gini) feature selection,
    PCA variance analysis, and t-SNE customer RFM segmentation.
    """
    set_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Sample for fast, reproducible MI & embedded selection
    rng = np.random.default_rng(random_seed)
    sample_n = min(30000, len(train_df))
    sample_idx = rng.choice(len(train_df), size=sample_n, replace=False)
    sub = train_df.iloc[sample_idx]
    X = sub[FEATURE_COLUMNS].fillna(0.0).to_numpy(dtype=np.float32)
    y = sub["y"].to_numpy(dtype=np.int32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. Filter: Mutual Information
    mi_scores = mutual_info_classif(X_scaled, y, random_state=random_seed)
    mi_norm = mi_scores / (mi_scores.max() + 1e-12)

    # 2. Embedded A: Random Forest Importance
    rf = RandomForestClassifier(
        n_estimators=120, max_depth=10, min_samples_leaf=20,
        random_state=random_seed, n_jobs=-1,
    )
    rf.fit(X, y)
    rf_imp = rf.feature_importances_
    rf_norm = rf_imp / (rf_imp.max() + 1e-12)

    # 3. Embedded B: L1 Logistic Regression
    l1_lr = LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, max_iter=300, random_state=random_seed)
    l1_lr.fit(X_scaled, y)
    l1_coef = np.abs(l1_lr.coef_.ravel())
    l1_norm = l1_coef / (l1_coef.max() + 1e-12)

    fs_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mutual_info": mi_scores,
        "mi_norm": mi_norm,
        "rf_importance": rf_imp,
        "rf_norm": rf_norm,
        "l1_abs_coef": l1_coef,
        "l1_norm": l1_norm,
    })
    fs_df["combined_score"] = (fs_df["mi_norm"] + fs_df["rf_norm"] + fs_df["l1_norm"]) / 3.0
    fs_df = fs_df.sort_values("combined_score", ascending=False).reset_index(drop=True)

    # 4. PCA on full scaled feature matrix
    pca = PCA(random_state=random_seed)
    pca.fit(X_scaled)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    # --- Figure 03: Feature Selection + PCA Cumulative Variance ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    top_k = fs_df.head(12).iloc[::-1]
    y_pos = np.arange(len(top_k))
    bar_h = 0.38
    axes[0].barh(y_pos + bar_h / 2, top_k["rf_norm"], height=bar_h, color=PALETTE["navy"], label="RF Importance (Embedded)")
    axes[0].barh(y_pos - bar_h / 2, top_k["mi_norm"], height=bar_h, color=PALETTE["teal"], label="Mutual Information (Filter)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_k["feature"], fontsize=8.8)
    axes[0].set_xlabel("Normalized Importance Score (0–1)")
    axes[0].set_title("Top 12 Engineered Features: Filter vs. Embedded")
    axes[0].legend(loc="lower right", fontsize=8.5)

    pcs = np.arange(1, len(cum_var) + 1)
    axes[1].plot(pcs, cum_var * 100, color=PALETTE["navy"], marker="o", markersize=4.5, linewidth=2.2, label="Cumulative Variance (%)")
    axes[1].axhline(90, color=PALETTE["amber"], linestyle="--", linewidth=1.5, label=f"90% Variance ({n_90} PCs)")
    axes[1].axhline(95, color=PALETTE["coral"], linestyle="--", linewidth=1.5, label=f"95% Variance ({n_95} PCs)")
    axes[1].axvline(n_90, color=PALETTE["amber"], linestyle=":", linewidth=1.2)
    axes[1].axvline(n_95, color=PALETTE["coral"], linestyle=":", linewidth=1.2)
    axes[1].set_xlabel("Number of Principal Components")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_title(f"PCA Dimensionality Reduction ({len(FEATURE_COLUMNS)} Features)")
    axes[1].set_ylim(0, 105)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig3_path = figures_dir / "03_feature_selection_and_pca.png"
    fig.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. t-SNE Customer RFM Segmentation
    rfm_cols = [
        "user_recency_days", "user_frequency_orders", "user_monetary_log",
        "user_avg_order_value_log", "user_unique_items", "user_avg_basket_size", "user_tenure_days",
    ]
    u_df = user_features_df[rfm_cols].dropna().copy()
    if len(u_df) > 2000:
        u_df = u_df.sample(n=2000, random_state=random_seed)
    X_u = StandardScaler().fit_transform(u_df.to_numpy(dtype=np.float32))

    kmeans = KMeans(n_clusters=4, random_state=random_seed, n_init=10)
    clusters = kmeans.fit_predict(X_u)
    sil = float(silhouette_score(X_u, clusters))

    # Label clusters semantically by mean monetary value
    u_df["cluster"] = clusters
    cluster_means = u_df.groupby("cluster")[["user_recency_days", "user_frequency_orders", "user_monetary_log"]].mean()
    order = cluster_means["user_monetary_log"].sort_values().index.tolist()
    seg_names = {
        order[0]: "Occasional / Low-Spend",
        order[1]: "Developing Buyers",
        order[2]: "Loyal Mid-Tier",
        order[3]: "VIP / High-Value Wholesale",
    }
    seg_colors = {
        order[0]: PALETTE["slate"],
        order[1]: PALETTE["amber"],
        order[2]: PALETTE["teal"],
        order[3]: PALETTE["navy"],
    }

    tsne = TSNE(n_components=2, perplexity=35, max_iter=600, random_state=random_seed, init="pca")
    emb = tsne.fit_transform(X_u)

    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=300)
    for cid in order:
        mask = clusters == cid
        ax.scatter(
            emb[mask, 0], emb[mask, 1],
            s=18, alpha=0.72, color=seg_colors[cid],
            label=f"{seg_names[cid]} (n={int(mask.sum())})",
            edgecolors="none",
        )
    ax.set_title(f"t-SNE 2D Projection of Customer RFM Segments (K=4, Silhouette = {sil:.3f}, n={len(u_df)})")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(loc="best", fontsize=8.8, markerscale=1.4)
    fig.tight_layout()
    fig4_path = figures_dir / "04_tsne_customer_segments.png"
    fig.savefig(fig4_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "sample_size": int(sample_n),
        "feature_rankings": fs_df.round(4).to_dict(orient="records"),
        "selected_features_top15": fs_df["feature"].head(15).tolist(),
        "pca_n_components_90pct": n_90,
        "pca_n_components_95pct": n_95,
        "pca_pc1_var_pct": round(float(pca.explained_variance_ratio_[0] * 100), 2),
        "pca_pc2_var_pct": round(float(pca.explained_variance_ratio_[1] * 100), 2),
        "tsne_sample_size": int(len(u_df)),
        "kmeans_silhouette_k4": round(sil, 4),
        "figures": {
            "feature_selection_and_pca": str(fig3_path),
            "tsne_customer_segments": str(fig4_path),
        },
    }

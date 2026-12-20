"""Data cleaning, outlier handling, temporal splitting, and EDA figure generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#DC2626",
    "slate": "#64748B",
    "light_bg": "#F8FAFC",
}


def set_plot_style() -> None:
    """Apply cohesive publication-grade matplotlib styling."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
    })


def clean_transactions(raw_df: pd.DataFrame, outlier_quantile: float = 0.995) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean raw UCI Online Retail transactions and return cleaning audit stats."""
    df = raw_df.copy()
    stats: Dict[str, Any] = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "missing_customer_id": int(df["CustomerID"].isna().sum()),
        "missing_description": int(df["Description"].isna().sum()),
        "exact_duplicates_raw": int(df.duplicated().sum()),
    }

    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = df["Description"].astype(str).str.strip()

    # Step-by-step audit counts
    cancelled_mask = df["InvoiceNo"].str.startswith("C")
    stats["cancelled_rows"] = int(cancelled_mask.sum())

    non_prod_mask = ~df["StockCode"].str.match(r"^\d{5}[A-Za-z]*$")
    stats["non_product_code_rows"] = int(non_prod_mask.sum())

    stats["non_positive_qty_rows"] = int((df["Quantity"] <= 0).sum())
    stats["non_positive_price_rows"] = int((df["UnitPrice"] <= 0).sum())

    # Apply sequential cleaning rules
    df = df.dropna(subset=["CustomerID"])
    df = df[raw_df.loc[df.index, "Description"].notna()]
    df = df[~df["InvoiceNo"].str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df[df["StockCode"].str.match(r"^\d{5}[A-Za-z]*$")]
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    stats["duplicates_removed_after_filter"] = int(before_dedup - len(df))

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Outlier winsorization for robust feature engineering (preserve raw columns too)
    qty_cap = float(df["Quantity"].quantile(outlier_quantile))
    price_cap = float(df["UnitPrice"].quantile(outlier_quantile))
    stats["quantity_cap_995"] = round(qty_cap, 2)
    stats["unit_price_cap_995"] = round(price_cap, 2)
    stats["quantity_outliers_capped"] = int((df["Quantity"] > qty_cap).sum())
    stats["unit_price_outliers_capped"] = int((df["UnitPrice"] > price_cap).sum())

    df["Quantity_capped"] = df["Quantity"].clip(upper=qty_cap)
    df["UnitPrice_capped"] = df["UnitPrice"].clip(upper=price_cap)
    df["TotalPrice_capped"] = df["Quantity_capped"] * df["UnitPrice_capped"]

    stats.update({
        "cleaned_rows": int(len(df)),
        "retention_rate_pct": round(100.0 * len(df) / stats["raw_rows"], 2),
        "unique_customers": int(df["CustomerID"].nunique()),
        "unique_items": int(df["StockCode"].nunique()),
        "unique_invoices": int(df["InvoiceNo"].nunique()),
        "unique_countries": int(df["Country"].nunique()),
        "uk_transaction_share_pct": round(100.0 * (df["Country"] == "United Kingdom").mean(), 2),
        "total_revenue_gbp": round(float(df["TotalPrice"].sum()), 2),
        "date_min": str(df["InvoiceDate"].min()),
        "date_max": str(df["InvoiceDate"].max()),
    })

    return df, stats


def split_temporal_windows(
    df: pd.DataFrame,
    train_hist_end: str,
    train_target_end: str,
    test_hist_end: str,
    test_target_end: str,
) -> Dict[str, pd.DataFrame]:
    """Create strict zero-leakage rolling temporal windows for training and testing."""
    return {
        "train_hist": df[df["InvoiceDate"] < train_hist_end].copy(),
        "train_target": df[(df["InvoiceDate"] >= train_hist_end) & (df["InvoiceDate"] < train_target_end)].copy(),
        "test_hist": df[df["InvoiceDate"] < test_hist_end].copy(),
        "test_target": df[(df["InvoiceDate"] >= test_hist_end) & (df["InvoiceDate"] < test_target_end)].copy(),
    }


def generate_eda_figures(cleaned_df: pd.DataFrame, config: Dict[str, Any], figures_dir: Path) -> Dict[str, str]:
    """Generate publication-quality EDA figures (01 and 02)."""
    set_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 01: Monthly Revenue & Order Volume + Temporal Split ---
    df_m = cleaned_df.copy()
    df_m["YearMonth"] = df_m["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    monthly = df_m.groupby("YearMonth").agg(
        revenue_k=("TotalPrice", lambda s: s.sum() / 1000.0),
        orders=("InvoiceNo", "nunique"),
        customers=("CustomerID", "nunique"),
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    x = np.arange(len(monthly))
    bars = ax1.bar(x, monthly["revenue_k"], width=0.58, color=PALETTE["navy"], alpha=0.88, label="Monthly Revenue (£k)")
    ax1.set_ylabel("Monthly Gross Revenue (£ Thousands)", color=PALETTE["navy"], fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=PALETTE["navy"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.strftime("%Y-%m") for d in monthly["YearMonth"]], rotation=30, ha="right")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, monthly["orders"], color=PALETTE["teal"], marker="o", linewidth=2.4, markersize=6, label="Unique Orders")
    ax2.set_ylabel("Unique Invoices (Orders)", color=PALETTE["teal"], fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=PALETTE["teal"])
    ax2.grid(False)
    ax2.set_ylim(0, monthly["orders"].max() * 1.26)

    # Temporal split boundary lines
    # 2011-09 is index 9; 2011-11 is index 11
    ax1.axvline(8.5, color=PALETTE["amber"], linestyle="--", linewidth=1.8)
    ax1.axvline(10.5, color=PALETTE["coral"], linestyle="--", linewidth=1.8)

    ymax = monthly["revenue_k"].max() * 1.18
    ax1.set_ylim(0, ymax)
    ax1.text(4.0, ymax * 0.93, "Train History\n(Dec 2010–Aug 2011)", ha="center", va="top", fontsize=9,
             color=PALETTE["navy"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#BFDBFE"))
    ax1.text(9.5, ymax * 0.93, "Train Target\n(Sep–Oct)", ha="center", va="top", fontsize=8.5,
             color="#92400E", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFBEB", edgecolor="#FDE68A"))
    ax1.text(11.5, ymax * 0.93, "Test Holdout\n(Nov–Dec)", ha="center", va="top", fontsize=8.5,
             color="#991B1B", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FECACA"))

    ax1.set_title("UCI Online Retail: Monthly Revenue, Order Volume & Zero-Leakage Temporal Split", pad=14)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig1_path = figures_dir / "01_eda_monthly_trends.png"
    fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 02: Log-Scale Distributions (Power-Law & Skewness) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300)

    user_freq = cleaned_df.groupby("CustomerID")["InvoiceNo"].nunique()
    axes[0].hist(np.log10(user_freq), bins=25, color=PALETTE["navy"], alpha=0.85, edgecolor="white")
    axes[0].set_title("Customer Order Frequency (Log10)")
    axes[0].set_xlabel("log10(Orders per Customer)")
    axes[0].set_ylabel("Number of Customers")
    axes[0].axvline(np.log10(user_freq.median()), color=PALETTE["amber"], linestyle="--", linewidth=1.8,
                    label=f"Median = {user_freq.median():.0f} orders")
    axes[0].legend(fontsize=8.5)

    item_pop = cleaned_df.groupby("StockCode")["CustomerID"].nunique()
    axes[1].hist(np.log10(item_pop), bins=25, color=PALETTE["teal"], alpha=0.85, edgecolor="white")
    axes[1].set_title("Item Popularity — Power-Law (Log10)")
    axes[1].set_xlabel("log10(Unique Buyers per Item)")
    axes[1].set_ylabel("Number of Products")
    p80 = item_pop.quantile(0.80)
    axes[1].axvline(np.log10(p80), color=PALETTE["coral"], linestyle="--", linewidth=1.8,
                    label=f"80th Pct = {p80:.0f} buyers")
    axes[1].legend(fontsize=8.5)

    order_val = cleaned_df.groupby("InvoiceNo")["TotalPrice"].sum()
    order_val_pos = order_val[order_val > 0]
    axes[2].hist(np.log10(order_val_pos), bins=30, color=PALETTE["amber"], alpha=0.85, edgecolor="white")
    axes[2].set_title("Order Value Distribution (Log10 £)")
    axes[2].set_xlabel("log10(Order Revenue in £)")
    axes[2].set_ylabel("Number of Invoices")
    axes[2].axvline(np.log10(order_val_pos.median()), color=PALETTE["navy"], linestyle="--", linewidth=1.8,
                    label=f"Median = £{order_val_pos.median():.0f}")
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Applied EDA: Heavy-Tailed User, Item, and Order Value Distributions", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig2_path = figures_dir / "02_eda_distributions.png"
    fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "eda_monthly_trends": str(fig1_path),
        "eda_distributions": str(fig2_path),
    }

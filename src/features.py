"""Leakage-free feature engineering, retrieval signals, and candidate generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


FEATURE_COLUMNS = [
    # User RFM & behavioral features
    "user_recency_days",
    "user_frequency_orders",
    "user_monetary_log",
    "user_avg_order_value_log",
    "user_unique_items",
    "user_avg_basket_size",
    "user_tenure_days",
    "user_avg_unit_price",
    "user_is_uk",
    "user_spend_tier_code",
    # Item features
    "item_purchase_count_log",
    "item_unique_buyers_log",
    "item_total_revenue_log",
    "item_avg_price",
    "item_recency_days",
    "item_popularity_rank_pct",
    "item_is_long_tail",
    # User-Item affinity, collaborative & content signals
    "ui_prev_bought_count",
    "ui_prev_qty_log",
    "ui_days_since_last_buy",
    "ui_price_ratio",
    "ui_popularity_score",
    "ui_item_knn_score",
    "ui_svd_score",
    "ui_content_tfidf_score",
]


@dataclass
class HistoricalRecommenderState:
    """All models/statistics fitted strictly on a historical window before the split cutoff."""
    cutoff_date: pd.Timestamp
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_to_idx: Dict[int, int]
    item_to_idx: Dict[str, int]
    user_features: pd.DataFrame
    item_features: pd.DataFrame
    item_descriptions: Dict[str, str]
    ui_matrix: csr_matrix
    ui_norm: csr_matrix
    item_sim_matrix: csr_matrix
    user_svd: np.ndarray
    item_svd: np.ndarray
    user_tfidf_profile: csr_matrix
    item_tfidf: csr_matrix
    pop_scores: np.ndarray
    pop_rank_order: np.ndarray
    long_tail_items: set
    user_item_history: Dict[Tuple[int, str], Tuple[int, float, float]]


def fit_historical_state(
    hist_df: pd.DataFrame,
    cutoff_date: str | pd.Timestamp,
    svd_components: int = 32,
    tfidf_max_features: int = 500,
    long_tail_percentile: float = 0.80,
    random_seed: int = 42,
) -> HistoricalRecommenderState:
    """Fit all RFM, item, collaborative (Item-KNN, SVD), and content (TF-IDF) signals strictly on hist_df."""
    cutoff = pd.Timestamp(cutoff_date)

    # 1. User RFM & behavioral features
    u_orders = hist_df.groupby(["CustomerID", "InvoiceNo"]).agg(
        order_val=("TotalPrice_capped", "sum"),
        basket_items=("StockCode", "nunique"),
    ).reset_index()
    u_order_stats = u_orders.groupby("CustomerID").agg(
        user_avg_order_value=("order_val", "mean"),
        user_avg_basket_size=("basket_items", "mean"),
    )

    u_agg = hist_df.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        first_purchase=("InvoiceDate", "min"),
        user_frequency_orders=("InvoiceNo", "nunique"),
        user_monetary=("TotalPrice_capped", "sum"),
        user_unique_items=("StockCode", "nunique"),
        user_avg_unit_price=("UnitPrice_capped", "mean"),
        country=("Country", lambda s: s.mode().iloc[0]),
    ).join(u_order_stats)

    u_agg["user_recency_days"] = (cutoff - u_agg["last_purchase"]).dt.total_seconds() / 86400.0
    u_agg["user_tenure_days"] = (u_agg["last_purchase"] - u_agg["first_purchase"]).dt.total_seconds() / 86400.0
    u_agg["user_monetary_log"] = np.log1p(u_agg["user_monetary"])
    u_agg["user_avg_order_value_log"] = np.log1p(u_agg["user_avg_order_value"])
    u_agg["user_is_uk"] = (u_agg["country"] == "United Kingdom").astype(int)

    # Socioeconomic / Spending Tier binning (tertiles strictly on historical monetary)
    q1, q2 = u_agg["user_monetary"].quantile([0.333, 0.667]).values
    u_agg["user_spend_tier"] = pd.cut(
        u_agg["user_monetary"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["Low", "Mid", "High"],
    ).astype(str)
    tier_map = {"Low": 0, "Mid": 1, "High": 2}
    u_agg["user_spend_tier_code"] = u_agg["user_spend_tier"].map(tier_map).astype(int)
    u_agg["user_tenure_group"] = np.where(u_agg["user_frequency_orders"] <= 1, "New/Single-Order", "Repeat")

    # 2. Item features
    i_agg = hist_df.groupby("StockCode").agg(
        item_purchase_count=("InvoiceNo", "nunique"),
        item_unique_buyers=("CustomerID", "nunique"),
        item_total_revenue=("TotalPrice_capped", "sum"),
        item_avg_price=("UnitPrice_capped", "mean"),
        item_last_sold=("InvoiceDate", "max"),
        description=("Description", lambda s: s.mode().iloc[0]),
    )
    i_agg["item_recency_days"] = (cutoff - i_agg["item_last_sold"]).dt.total_seconds() / 86400.0
    i_agg["item_purchase_count_log"] = np.log1p(i_agg["item_purchase_count"])
    i_agg["item_unique_buyers_log"] = np.log1p(i_agg["item_unique_buyers"])
    i_agg["item_total_revenue_log"] = np.log1p(i_agg["item_total_revenue"])
    i_agg["item_popularity_rank_pct"] = i_agg["item_unique_buyers"].rank(pct=True)

    pop_cutoff = i_agg["item_unique_buyers"].quantile(long_tail_percentile)
    i_agg["item_is_long_tail"] = (i_agg["item_unique_buyers"] <= pop_cutoff).astype(int)
    long_tail_items = set(i_agg.index[i_agg["item_is_long_tail"] == 1])

    # Index mappings
    user_ids = u_agg.index.to_numpy()
    item_ids = i_agg.index.to_numpy()
    user_to_idx = {int(u): idx for idx, u in enumerate(user_ids)}
    item_to_idx = {str(it): idx for idx, it in enumerate(item_ids)}

    # 3. User-Item interaction matrix (log1p purchase count)
    ui_agg = hist_df.groupby(["CustomerID", "StockCode"]).agg(
        cnt=("InvoiceNo", "nunique"),
        qty=("Quantity_capped", "sum"),
        last_dt=("InvoiceDate", "max"),
    ).reset_index()
    ui_agg["days_since"] = (cutoff - ui_agg["last_dt"]).dt.total_seconds() / 86400.0

    user_item_history: Dict[Tuple[int, str], Tuple[int, float, float]] = {
        (int(r.CustomerID), str(r.StockCode)): (int(r.cnt), float(r.qty), float(r.days_since))
        for r in ui_agg.itertuples(index=False)
    }

    rows = ui_agg["CustomerID"].map(user_to_idx).to_numpy()
    cols = ui_agg["StockCode"].map(item_to_idx).to_numpy()
    vals = np.log1p(ui_agg["cnt"].to_numpy(dtype=np.float32))
    ui_matrix = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(item_ids)), dtype=np.float32)

    # 4. Item-KNN cosine similarity matrix (column L2-normalized)
    item_col_norm = normalize(ui_matrix, norm="l2", axis=0)
    item_sim_matrix = (item_col_norm.T @ item_col_norm).tocsr()
    item_sim_matrix.setdiag(0.0)
    item_sim_matrix.eliminate_zeros()
    ui_norm = normalize(ui_matrix, norm="l2", axis=1)

    # 5. TruncatedSVD Matrix Factorization
    n_comp = min(svd_components, min(ui_matrix.shape) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=random_seed)
    user_svd = svd.fit_transform(ui_matrix).astype(np.float32)
    item_svd = svd.components_.T.astype(np.float32)

    # 6. Content-Based TF-IDF
    descriptions = i_agg["description"].fillna("").tolist()
    tfidf = TfidfVectorizer(max_features=tfidf_max_features, stop_words="english", ngram_range=(1, 2))
    item_tfidf = tfidf.fit_transform(descriptions).astype(np.float32)
    user_tfidf_profile = normalize(ui_norm @ item_tfidf, norm="l2", axis=1).tocsr()

    # 7. Popularity score
    pop_raw = i_agg["item_unique_buyers"].to_numpy(dtype=np.float32)
    pop_scores = np.log1p(pop_raw) / (np.log1p(pop_raw.max()) + 1e-8)
    pop_rank_order = np.argsort(-pop_scores)

    item_descriptions = i_agg["description"].to_dict()

    return HistoricalRecommenderState(
        cutoff_date=cutoff,
        user_ids=user_ids,
        item_ids=item_ids,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        user_features=u_agg,
        item_features=i_agg,
        item_descriptions=item_descriptions,
        ui_matrix=ui_matrix,
        ui_norm=ui_norm,
        item_sim_matrix=item_sim_matrix,
        user_svd=user_svd,
        item_svd=item_svd,
        user_tfidf_profile=user_tfidf_profile,
        item_tfidf=item_tfidf,
        pop_scores=pop_scores,
        pop_rank_order=pop_rank_order,
        long_tail_items=long_tail_items,
        user_item_history=user_item_history,
    )


def generate_candidate_dataset(
    state: HistoricalRecommenderState,
    target_users: List[int],
    target_df: pd.DataFrame | None = None,
    pool_size: int = 100,
) -> pd.DataFrame:
    """
    Stage-1 Retrieval + Stage-2 Feature Matrix construction.
    Generates M=pool_size candidates per user strictly from HistoricalRecommenderState (zero target leakage).
    If target_df is provided, attaches ground-truth binary label y.
    """
    valid_users = [int(u) for u in target_users if int(u) in state.user_to_idx]
    u_indices = np.array([state.user_to_idx[u] for u in valid_users], dtype=np.int32)

    # Batch-compute retrieval scores for valid_users
    knn_scores_mat = (state.ui_norm[u_indices] @ state.item_sim_matrix).toarray()
    svd_scores_mat = state.user_svd[u_indices] @ state.item_svd.T
    tfidf_scores_mat = (state.user_tfidf_profile[u_indices] @ state.item_tfidf.T).toarray()

    # Build ground-truth lookup if target_df given
    pos_pairs = set()
    if target_df is not None:
        t_pairs = target_df[["CustomerID", "StockCode"]].drop_duplicates()
        pos_pairs = set(zip(t_pairs["CustomerID"].astype(int), t_pairs["StockCode"].astype(str)))

    cand_u_list: List[int] = []
    cand_i_list: List[str] = []
    cand_knn: List[float] = []
    cand_svd: List[float] = []
    cand_tfidf: List[float] = []
    cand_pop: List[float] = []

    n_items = len(state.item_ids)
    k_each = max(25, pool_size // 3)

    for row_pos, (uid, uidx) in enumerate(zip(valid_users, u_indices)):
        # 1. Previously bought items (repeat candidates)
        prev_items = state.ui_matrix[uidx].indices
        # 2. Top KNN
        knn_row = knn_scores_mat[row_pos]
        top_knn = np.argpartition(-knn_row, min(k_each, n_items - 1))[:k_each]
        # 3. Top SVD
        svd_row = svd_scores_mat[row_pos]
        top_svd = np.argpartition(-svd_row, min(k_each, n_items - 1))[:k_each]
        # 4. Top TF-IDF
        tfidf_row = tfidf_scores_mat[row_pos]
        top_tfidf = np.argpartition(-tfidf_row, min(k_each, n_items - 1))[:k_each]

        # Union preserving priority: repeat -> knn -> svd -> tfidf -> popularity
        seen = set()
        selected: List[int] = []
        # Sort prev_items by interaction strength
        if len(prev_items) > 0:
            prev_sorted = prev_items[np.argsort(-state.ui_matrix[uidx, prev_items].toarray().ravel())][:40]
        else:
            prev_sorted = np.array([], dtype=np.int32)

        for arr in (
            prev_sorted,
            top_knn[np.argsort(-knn_row[top_knn])],
            top_svd[np.argsort(-svd_row[top_svd])],
            top_tfidf[np.argsort(-tfidf_row[top_tfidf])],
            state.pop_rank_order[:pool_size],
        ):
            for idx in arr:
                idx_int = int(idx)
                if idx_int not in seen:
                    seen.add(idx_int)
                    selected.append(idx_int)
                    if len(selected) >= pool_size:
                        break
            if len(selected) >= pool_size:
                break

        for idx_int in selected:
            cand_u_list.append(uid)
            cand_i_list.append(str(state.item_ids[idx_int]))
            cand_knn.append(float(knn_row[idx_int]))
            cand_svd.append(float(svd_row[idx_int]))
            cand_tfidf.append(float(tfidf_row[idx_int]))
            cand_pop.append(float(state.pop_scores[idx_int]))

    df = pd.DataFrame({
        "CustomerID": cand_u_list,
        "StockCode": cand_i_list,
        "ui_popularity_score": cand_pop,
        "ui_item_knn_score": cand_knn,
        "ui_svd_score": cand_svd,
        "ui_content_tfidf_score": cand_tfidf,
    })

    # Attach user-item historical interaction features
    prev_cnt = np.zeros(len(df), dtype=np.float32)
    prev_qty = np.zeros(len(df), dtype=np.float32)
    days_last = np.full(len(df), 365.0, dtype=np.float32)
    for idx, (u, it) in enumerate(zip(cand_u_list, cand_i_list)):
        rec = state.user_item_history.get((u, it))
        if rec is not None:
            prev_cnt[idx] = rec[0]
            prev_qty[idx] = rec[1]
            days_last[idx] = rec[2]
    df["ui_prev_bought_count"] = prev_cnt
    df["ui_prev_qty_log"] = np.log1p(prev_qty)
    df["ui_days_since_last_buy"] = days_last

    # Merge user & item features
    u_cols = [
        "user_recency_days", "user_frequency_orders", "user_monetary_log",
        "user_avg_order_value_log", "user_unique_items", "user_avg_basket_size",
        "user_tenure_days", "user_avg_unit_price", "user_is_uk",
        "user_spend_tier_code", "user_spend_tier", "user_tenure_group", "country",
    ]
    i_cols = [
        "item_purchase_count_log", "item_unique_buyers_log", "item_total_revenue_log",
        "item_avg_price", "item_recency_days", "item_popularity_rank_pct", "item_is_long_tail",
    ]
    df = df.merge(state.user_features[u_cols], left_on="CustomerID", right_index=True, how="left")
    df = df.merge(state.item_features[i_cols], left_on="StockCode", right_index=True, how="left")

    df["ui_price_ratio"] = np.clip(
        df["item_avg_price"] / (df["user_avg_unit_price"] + 0.01), 0.0, 20.0
    )

    if target_df is not None:
        df["y"] = [1 if (u, it) in pos_pairs else 0 for u, it in zip(cand_u_list, cand_i_list)]

    return df

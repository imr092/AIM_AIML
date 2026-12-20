"""Data acquisition, loading, and Data Dictionary generation."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load centralized YAML configuration."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_raw_data(config: Dict[str, Any]) -> Path:
    """Ensure the raw UCI Online Retail dataset exists locally; download if missing."""
    raw_csv = PROJECT_ROOT / config["data"]["raw_csv"]
    raw_xlsx = PROJECT_ROOT / config["data"]["raw_xlsx"]
    if raw_csv.exists():
        return raw_csv
    raw_xlsx.parent.mkdir(parents=True, exist_ok=True)
    if not raw_xlsx.exists():
        url = config["data"]["source_url"]
        urllib.request.urlretrieve(url, raw_xlsx)
    df = pd.read_excel(raw_xlsx, engine="openpyxl")
    df.to_csv(raw_csv, index=False)
    return raw_csv


def load_raw_data(config: Dict[str, Any]) -> pd.DataFrame:
    """Load raw UCI Online Retail transactions from cached CSV or Excel."""
    raw_csv = ensure_raw_data(config)
    df = pd.read_csv(
        raw_csv,
        dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str},
        parse_dates=["InvoiceDate"],
    )
    return df


def build_data_dictionary(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, save_path: Path | None = None) -> list[dict[str, Any]]:
    """Build a structured data dictionary covering raw and derived variables."""
    entries = [
        {
            "variable": "InvoiceNo",
            "role": "Identifier",
            "type": "Nominal (String)",
            "unit": "N/A",
            "allowed_values": "6-digit integer string; prefix 'C' denotes cancellation (removed in cleaning)",
            "raw_missing": int(raw_df["InvoiceNo"].isna().sum()),
            "raw_unique": int(raw_df["InvoiceNo"].nunique()),
            "description": "Unique transaction invoice number assigned to each order.",
        },
        {
            "variable": "StockCode",
            "role": "Item ID",
            "type": "Nominal (String)",
            "unit": "N/A",
            "allowed_values": "5-digit product code with optional letter suffix (regex ^\\d{5}[A-Za-z]*$)",
            "raw_missing": int(raw_df["StockCode"].isna().sum()),
            "raw_unique": int(raw_df["StockCode"].nunique()),
            "description": "Unique product (SKU) identifier; non-product fees (POST, DOT, M, BANK CHARGES) removed.",
        },
        {
            "variable": "Description",
            "role": "Text Feature",
            "type": "Text (String)",
            "unit": "N/A",
            "allowed_values": "Non-empty uppercase English product name",
            "raw_missing": int(raw_df["Description"].isna().sum()),
            "raw_unique": int(raw_df["Description"].nunique()),
            "description": "Product name used for TF-IDF content-based similarity features.",
        },
        {
            "variable": "Quantity",
            "role": "Numeric Feature",
            "type": "Discrete Integer",
            "unit": "Units per line item",
            "allowed_values": f"Positive integers (>0); winsorized at 99.5th pct ({cleaned_df['Quantity_capped'].max():.0f}) for feature aggregation",
            "raw_missing": int(raw_df["Quantity"].isna().sum()),
            "raw_unique": int(raw_df["Quantity"].nunique()),
            "description": "Number of units of each product purchased per transaction line.",
        },
        {
            "variable": "InvoiceDate",
            "role": "Temporal Index",
            "type": "Datetime (Timestamp)",
            "unit": "YYYY-MM-DD HH:MM:SS",
            "allowed_values": f"{raw_df['InvoiceDate'].min()} to {raw_df['InvoiceDate'].max()}",
            "raw_missing": int(raw_df["InvoiceDate"].isna().sum()),
            "raw_unique": int(raw_df["InvoiceDate"].nunique()),
            "description": "Exact date and time the invoice was generated; governs strict temporal splitting.",
        },
        {
            "variable": "UnitPrice",
            "role": "Numeric Feature",
            "type": "Continuous Float",
            "unit": "GBP (£)",
            "allowed_values": f"Positive float (>0); winsorized at 99.5th pct (£{cleaned_df['UnitPrice_capped'].max():.2f}) for feature aggregation",
            "raw_missing": int(raw_df["UnitPrice"].isna().sum()),
            "raw_unique": int(raw_df["UnitPrice"].nunique()),
            "description": "Product unit price in British Pounds Sterling.",
        },
        {
            "variable": "CustomerID",
            "role": "User ID",
            "type": "Nominal (Integer ID)",
            "unit": "N/A",
            "allowed_values": "5-digit integer customer identifier (non-null required for personalization)",
            "raw_missing": int(raw_df["CustomerID"].isna().sum()),
            "raw_unique": int(raw_df["CustomerID"].nunique()),
            "description": "Unique customer identifier; 135,080 guest/missing rows removed before personalized modeling.",
        },
        {
            "variable": "Country",
            "role": "Sensitive / Geographic Attribute",
            "type": "Nominal (String)",
            "unit": "N/A",
            "allowed_values": f"{int(cleaned_df['Country'].nunique())} countries (89.2% United Kingdom, 10.8% International)",
            "raw_missing": int(raw_df["Country"].isna().sum()),
            "raw_unique": int(raw_df["Country"].nunique()),
            "description": "Customer country of residence; used for geographic fairness auditing (UK vs. International).",
        },
        {
            "variable": "TotalPrice",
            "role": "Derived Feature",
            "type": "Continuous Float",
            "unit": "GBP (£)",
            "allowed_values": "Quantity * UnitPrice (> 0)",
            "raw_missing": 0,
            "raw_unique": int(cleaned_df["TotalPrice"].nunique()),
            "description": "Derived line-item gross revenue used for RFM Monetary value and business KPIs.",
        },
        {
            "variable": "Target (y)",
            "role": "Supervised Label",
            "type": "Binary Integer",
            "unit": "{0, 1}",
            "allowed_values": "1 = user purchased candidate item in future target window; 0 = not purchased",
            "raw_missing": 0,
            "raw_unique": 2,
            "description": "Future purchase indicator for two-stage candidate re-ranking under strict temporal holdout.",
        },
    ]

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)
    return entries

"""Standalone loader for the public HuggingFace Osama-Ansar/pakistani-fashion-catalogue dataset."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=Osama-Ansar%2Fpakistani-fashion-catalogue"
    "&config=default&split=train&offset=0&length=100"
)
HF_SOURCE_URL = "https://huggingface.co/datasets/Osama-Ansar/pakistani-fashion-catalogue"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad"]


def fetch_hf_pakistani_catalogue(limit: int = 75) -> pd.DataFrame:
    """Fetch public product rows from HuggingFace without auth and normalize to ecosystem schema."""
    resp = httpx.get(HF_ROWS_URL, timeout=15.0, follow_redirects=True)
    resp.raise_for_status()
    payload = resp.json()
    raw_rows = payload.get("rows", [])[:limit]
    if not raw_rows:
        raise ValueError("HuggingFace dataset response contained zero rows.")

    today = date.today().isoformat()
    normalized = []
    for idx, item in enumerate(raw_rows, start=1):
        r = item["row"]
        price_val = float(r.get("price_pkr") or 0.0)
        normalized.append(
            {
                "product_id": f"HF-PK-{idx:03d}",
                "sku_code": str(r.get("id") or f"HF-{idx:03d}"),
                "title": str(r.get("name") or "Pakistani Fashion Item"),
                "brand": str(r.get("brand") or "Pakistani Retailer"),
                "category": str(r.get("category") or "Apparel"),
                "sub_category": str(r.get("gender") or "Women"),
                "fabric": f"Color: {r.get('colors') or 'Standard'}",
                "piece_count": str(r.get("sizes") or "Standard"),
                "price_pkr": price_val,
                "sale_price_pkr": price_val,
                "city_focus": CITIES[(idx - 1) % len(CITIES)],
                "availability_status": "In Stock",
                "record_type": "reference",
                "data_source": "HuggingFace Osama-Ansar/pakistani-fashion-catalogue",
                "source_url": str(r.get("product_url") or HF_SOURCE_URL),
                "collection_date": today,
                "reuse_permission": "Public HuggingFace dataset (license: other; attribution retained)",
            }
        )
    return pd.DataFrame(normalized)


def main():
    out_path = DATA_DIR / "hf_reference_catalogue.csv"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = fetch_hf_pakistani_catalogue()
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Loaded {len(df)} reference products from HuggingFace into {out_path}")


if __name__ == "__main__":
    main()

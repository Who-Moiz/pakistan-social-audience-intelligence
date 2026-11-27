"""Export strict 12-column campaign CSV and ecosystem signals for Project 2 / Phase 4."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backend.db import get_connection
from backend.ml_pipeline import run_anomaly_detection, run_audience_clustering

EXPORT_DIR = Path(__file__).resolve().parents[1] / "exports"

# Exact 12-column order required by Project 2 Spark & Pandas schema validation
AD_BUDGET_COLUMNS = [
    "date",
    "campaign",
    "platform",
    "impressions",
    "clicks",
    "spend",
    "conversions",
    "revenue",
    "age",
    "gender",
    "city",
    "device",
]
AD_BUDGET_PLATFORMS = ("Facebook", "Instagram", "Google", "TikTok", "YouTube")
PAKISTANI_CITIES = ("Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad")


def export_for_budget_optimizer(
    db_path: Path | None = None,
    export_dir: Path = EXPORT_DIR,
    rows_target: int = 2500,
) -> dict:
    """Generate ad_budget_campaigns.csv (12-col contract) and ecosystem_signals.json."""
    export_dir.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)
    try:
        posts_df = pd.read_sql_query("SELECT * FROM posts", conn)
        comments_df = pd.read_sql_query(
            """
            SELECT c.post_id, c.sentiment, c.purchase_intent, c.topic, p.platform, p.campaign
            FROM comments c
            JOIN posts p ON c.post_id = p.post_id
            """,
            conn,
        )
    finally:
        conn.close()

    clustering = run_audience_clustering(db_path=db_path)
    anomalies = run_anomaly_detection(db_path=db_path)

    rng = np.random.default_rng(42)

    # Derive empirical platform multipliers from comments intent & sentiment.
    intent_boost = {}
    for plat in AD_BUDGET_PLATFORMS:
        sub = comments_df[comments_df["platform"] == plat]
        if sub.empty:
            intent_boost[plat] = 1.15 if plat == "Google" else 1.0
        else:
            high_share = (sub["purchase_intent"] == "High intent").mean()
            neg_share = (sub["sentiment"] == "Negative").mean()
            intent_boost[plat] = max(0.75, 1.0 + high_share * 0.9 - neg_share * 0.45)

    base_ctr = {
        "Facebook": 0.022,
        "Instagram": 0.031,
        "Google": 0.041,
        "TikTok": 0.034,
        "YouTube": 0.020,
    }
    base_cvr = {
        "Facebook": 0.036,
        "Instagram": 0.046,
        "Google": 0.068,
        "TikTok": 0.031,
        "YouTube": 0.035,
    }
    base_cpc = {
        "Facebook": 22.0,
        "Instagram": 26.0,
        "Google": 38.0,
        "TikTok": 15.0,
        "YouTube": 20.0,
    }

    campaign_slugs = {
        "Eid Collection": "eid_collection",
        "11.11 Sale": "sale_11_11",
        "12.12 Sale": "sale_12_12",
        "Summer Lawn": "summer_lawn",
    }

    sample_posts = posts_df.sample(min(rows_target, len(posts_df)), random_state=42)
    records = []
    base_dt = np.datetime64("2026-01-01")

    for idx, (_, p) in enumerate(sample_posts.iterrows()):
        # Project ~20% into Google search capture rows so all 5 ad_budget platforms exist.
        plat = "Google" if idx % 5 == 0 else str(p["platform"])
        if plat not in AD_BUDGET_PLATFORMS:
            plat = "Instagram"

        camp_key = campaign_slugs.get(str(p["campaign"]), "lawn_campaign")
        camp_name = f"{plat.lower()}_{camp_key}"

        impressions = max(500, int(p["views"]))
        ctr = min(0.15, base_ctr[plat] * intent_boost[plat] * rng.uniform(0.8, 1.2))
        clicks = int(min(impressions, max(1, rng.binomial(impressions, ctr))))
        cvr = min(0.25, base_cvr[plat] * intent_boost[plat] * rng.uniform(0.85, 1.15))
        conversions = int(min(clicks, rng.binomial(clicks, cvr)))
        spend = round(float(clicks * base_cpc[plat] * rng.uniform(0.80, 1.20)), 2)
        avg_order_pkr = float(rng.uniform(3400, 7200))
        revenue = round(float(conversions * avg_order_pkr), 2)

        obs_date = str(base_dt + np.timedelta64(int(idx % 330), "D"))
        records.append(
            {
                "date": obs_date,
                "campaign": camp_name,
                "platform": plat,
                "impressions": impressions,
                "clicks": clicks,
                "spend": spend,
                "conversions": conversions,
                "revenue": revenue,
                "age": int(rng.integers(20, 56)),
                "gender": str(rng.choice(["Female", "Male", "Unspecified"], p=[0.74, 0.21, 0.05])),
                "city": str(rng.choice(PAKISTANI_CITIES, p=[0.34, 0.30, 0.16, 0.11, 0.09])),
                "device": str(rng.choice(["Mobile", "Desktop", "Tablet"], p=[0.78, 0.17, 0.05])),
            }
        )

    export_df = pd.DataFrame(records, columns=AD_BUDGET_COLUMNS)
    csv_path = export_dir / "ad_budget_campaigns.csv"
    export_df.to_csv(csv_path, index=False)

    # Optionally mirror into Project 2 data/generated if configured
    mirror_raw = os.getenv("OPTIMIZER_EXPORT_COPY_PATH", "").strip()
    if mirror_raw:
        mirror_path = (
            (Path(__file__).resolve().parents[1] / mirror_raw).resolve()
            if not Path(mirror_raw).is_absolute()
            else Path(mirror_raw)
        )
        if mirror_path.parent.exists():
            export_df.to_csv(mirror_path, index=False)

    anomaly_platforms = {a["platform"] for a in anomalies.get("anomalies", []) if "Backlash" in a["anomaly_type"] or "Complaint" in a["anomaly_type"]}
    dominant_seg = clustering["segments"][0]["segment_name"] if clustering["segments"] else "High-Intent Buyers"

    platform_signals = []
    for plat in AD_BUDGET_PLATFORMS:
        sub = comments_df[comments_df["platform"] == plat]
        if sub.empty:
            avg_sent = 0.18
            neg_pct = 12.0
        else:
            sent_scores = sub["sentiment"].map({"Positive": 0.6, "Neutral": 0.0, "Negative": -0.6}).fillna(0.0)
            avg_sent = round(float(sent_scores.mean()), 4)
            neg_pct = round(float((sub["sentiment"] == "Negative").mean() * 100), 2)

        has_anomaly = plat in anomaly_platforms
        platform_signals.append(
            {
                "platform": plat,
                "avg_sentiment": avg_sent,
                "negative_share_pct": neg_pct,
                "dominant_cluster": dominant_seg,
                "anomaly_flag": has_anomaly,
                "anomaly_reason": (
                    "Elevated delivery complaint spike detected in audience comments"
                    if has_anomaly
                    else None
                ),
                "recommended_min_share": 0.05,
                "recommended_max_share": 0.35 if has_anomaly else 0.45,
            }
        )

    signals_payload = {
        "project": "Project 3 / Phase 3 -> Project 2 / Phase 4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_budget_pkr": 1_000_000,
        "exported_rows": len(export_df),
        "platform_signals": platform_signals,
    }
    signals_path = export_dir / "ecosystem_signals.json"
    signals_path.write_text(json.dumps(signals_payload, indent=2), encoding="utf-8")

    return {
        "csv_path": str(csv_path),
        "signals_path": str(signals_path),
        "rows_exported": len(export_df),
        "platforms": sorted(export_df["platform"].unique().tolist()),
        "signals": signals_payload,
    }

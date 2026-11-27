"""ML pipeline: TF-IDF + K-Means audience clustering and Isolation Forest anomaly detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.db import get_connection

SEGMENT_META = {
    "Discounts": (
        "Discount-Focused Commenters",
        "Wait for 11.11 / 12.12 markdowns, bundle codes, or Eid flash offers before checkout.",
        "Launch 48-hour tiered coupon codes and visible bundle savings on Sale Announcements.",
    ),
    "Price inquiry": (
        "Discount-Focused Commenters",
        "Ask for PKR pricing upfront and push back when unstitched vs stitched prices are missing.",
        "Pin transparent PKR prices (unstitched & stitched) in the first caption line and video overlay.",
    ),
    "Delivery complaint": (
        "Delivery-Concerned Shoppers",
        "Frustrated by courier delays, missing tracking links, or failed Cash-on-Delivery calls.",
        "Deploy proactive WhatsApp tracking alerts and SLA guarantees during Eid/11.11 surges.",
    ),
    "Delivery": (
        "Delivery-Concerned Shoppers",
        "Need clear COD fees and city-wise shipping ETAs (Lahore, Karachi, Islamabad) before ordering.",
        "Highlight city-specific delivery timelines and COD eligibility in pinned comments.",
    ),
    "Availability": (
        "Availability/Sizing Seekers",
        "Check city store stock, restock dates, and color availability before committing.",
        "Enable automated restock alerts and tag city outlet availability in Reel captions.",
    ),
    "Sizing": (
        "Availability/Sizing Seekers",
        "Ask for stitched shirt lengths, chest measurements, and XL/XS availability.",
        "Embed a 3-second size-chart frame inside Styling Videos and product carousels.",
    ),
    "Purchase interest": (
        "High-Intent Buyers",
        "Ready to order immediately; request WhatsApp/DM links and checkout steps.",
        "Route comments to automated DM/WhatsApp catalog links to cut drop-off.",
    ),
    "Fabric quality": (
        "Fabric Quality Evaluators",
        "Compare lawn thread count (90/70, Swiss voile), embroidery finish, and wash durability.",
        "Shoot close-up daylight fabric drape Reels to convert quality-focused browsers.",
    ),
}


def run_audience_clustering(db_path: Path | None = None, n_clusters: int = 5) -> dict:
    """Cluster comments using TF-IDF + behavioral metadata and compute cluster quality metrics."""
    conn = get_connection(db_path)
    try:
        comments_df = pd.read_sql_query(
            """
            SELECT c.id, c.post_id, c.comment_text, c.language_type, c.topic,
                   c.sentiment, c.purchase_intent, p.platform, p.campaign
            FROM comments c
            LEFT JOIN posts p ON c.post_id = p.post_id
            """,
            conn,
        )
    finally:
        conn.close()

    if comments_df.empty:
        return {"metrics": {}, "segments": [], "scatter_points": []}

    vectorizer = TfidfVectorizer(max_features=350, ngram_range=(1, 2), min_df=2)
    tfidf_mat = vectorizer.fit_transform(comments_df["comment_text"].fillna(""))

    encoder = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
    cat_mat = encoder.fit_transform(
        comments_df[["topic", "language_type", "purchase_intent", "sentiment"]].fillna("Unknown")
    )
    # Weight structured intent/topic features alongside text tokens for clean semantic separation.
    features = hstack([tfidf_mat, csr_matrix(cat_mat * 1.4)]).tocsr()

    k = min(n_clusters, max(2, len(comments_df) // 20))
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(features)
    comments_df["cluster_id"] = labels

    # Evaluate Silhouette & Davies-Bouldin on deterministic stratified sample for fast responsiveness.
    sample_n = min(2500, len(comments_df))
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(comments_df), size=sample_n, replace=False)
    dense_sample = features[sample_idx].toarray()
    sample_labels = labels[sample_idx]
    unique_sample = len(np.unique(sample_labels))
    sil = (
        round(float(silhouette_score(dense_sample, sample_labels)), 4)
        if unique_sample > 1
        else 0.0
    )
    dbi = (
        round(float(davies_bouldin_score(dense_sample, sample_labels)), 4)
        if unique_sample > 1
        else 0.0
    )

    svd = TruncatedSVD(n_components=2, random_state=42)
    coords = svd.fit_transform(features)
    comments_df["x"] = np.round(coords[:, 0], 4)
    comments_df["y"] = np.round(coords[:, 1], 4)

    segments = []
    used_names: dict[str, int] = {}
    for cid, grp in comments_df.groupby("cluster_id"):
        dom_topic = grp["topic"].mode().iloc[0]
        base_name, need_summary, action = SEGMENT_META.get(
            dom_topic,
            (
                f"Segment {cid + 1}",
                "Mixed inquiry audience.",
                "Monitor topic mix and respond promptly.",
            ),
        )
        used_names[base_name] = used_names.get(base_name, 0) + 1
        label_name = (
            base_name
            if used_names[base_name] == 1
            else f"{base_name} ({dom_topic})"
        )

        total = len(grp)
        neg_pct = round(float((grp["sentiment"] == "Negative").mean() * 100), 1)
        high_intent_pct = round(float((grp["purchase_intent"] == "High intent").mean() * 100), 1)
        top_langs = grp["language_type"].value_counts().head(2).to_dict()
        top_topics = grp["topic"].value_counts().head(3).to_dict()
        samples = grp["comment_text"].drop_duplicates().head(4).tolist()

        segments.append(
            {
                "cluster_id": int(cid),
                "segment_name": label_name,
                "comment_count": int(total),
                "share_pct": round(total / len(comments_df) * 100, 1),
                "dominant_topic": dom_topic,
                "negative_pct": neg_pct,
                "high_intent_pct": high_intent_pct,
                "top_languages": top_langs,
                "top_topics": top_topics,
                "need_summary": need_summary,
                "recommended_action": action,
                "sample_comments": samples,
            }
        )

    segments.sort(key=lambda s: s["comment_count"], reverse=True)
    name_map = {s["cluster_id"]: s["segment_name"] for s in segments}
    comments_df["segment_name"] = comments_df["cluster_id"].map(name_map)

    scatter_df = comments_df.sample(min(450, len(comments_df)), random_state=42)
    scatter_points = scatter_df[
        ["x", "y", "cluster_id", "segment_name", "topic", "language_type", "sentiment", "comment_text"]
    ].to_dict(orient="records")

    return {
        "metrics": {
            "algorithm": "TF-IDF + KMeans",
            "n_clusters": int(k),
            "total_comments_clustered": int(len(comments_df)),
            "silhouette_score": sil,
            "davies_bouldin_index": dbi,
        },
        "segments": segments,
        "scatter_points": scatter_points,
    }


def run_anomaly_detection(db_path: Path | None = None, limit: int = 35) -> dict:
    """Detect viral spikes, engagement drops, and complaint storms with peer comparison."""
    conn = get_connection(db_path)
    try:
        posts_df = pd.read_sql_query("SELECT * FROM posts", conn)
        comment_stats = pd.read_sql_query(
            """
            SELECT post_id,
                   COUNT(*) AS linked_comments,
                   AVG(CASE WHEN sentiment = 'Negative' THEN 1.0 ELSE 0.0 END) AS negative_share,
                   AVG(CASE WHEN topic = 'Delivery complaint' THEN 1.0 ELSE 0.0 END) AS complaint_share
            FROM comments
            GROUP BY post_id
            """,
            conn,
        )
    finally:
        conn.close()

    if posts_df.empty:
        return {"summary": {}, "anomalies": []}

    df = posts_df.merge(comment_stats, on="post_id", how="left")
    df["linked_comments"] = df["linked_comments"].fillna(0).astype(int)
    df["negative_share"] = df["negative_share"].fillna(0.0)
    df["complaint_share"] = df["complaint_share"].fillna(0.0)
    df["engagement_rate"] = (df["likes"] + df["comments_count"] + df["shares"]) / np.maximum(
        df["views"], 1
    )

    # Peer-group medians by (platform, content_type)
    peer = (
        df.groupby(["platform", "content_type"])
        .agg(
            peer_median_views=("views", "median"),
            peer_median_eng=("engagement_rate", "median"),
            peer_median_neg=("negative_share", "median"),
        )
        .reset_index()
    )
    df = df.merge(peer, on=["platform", "content_type"], how="left")

    feature_cols = [
        "views",
        "likes",
        "comments_count",
        "shares",
        "engagement_rate",
        "negative_share",
        "complaint_share",
    ]
    scaled = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=float))
    iso = IsolationForest(contamination=0.025, random_state=42)
    df["iso_pred"] = iso.fit_predict(scaled)
    df["anomaly_score"] = -iso.score_samples(scaled)

    # Robust MAD Z-score on views & complaint share
    med_views = df["views"].median()
    mad_views = np.median(np.abs(df["views"] - med_views)) or 1.0
    df["views_z"] = 0.6745 * (df["views"] - med_views) / mad_views

    med_comp = df["complaint_share"].median()
    mad_comp = np.median(np.abs(df["complaint_share"] - med_comp)) or 0.05
    df["complaint_z"] = 0.6745 * (df["complaint_share"] - med_comp) / mad_comp

    flagged = df[(df["iso_pred"] == -1) | (df["complaint_share"] >= 0.40)].copy()
    flagged = flagged.sort_values("anomaly_score", ascending=False).head(limit)

    def classify_reason(row) -> tuple[str, str]:
        if row["complaint_share"] >= 0.35 or row["negative_share"] >= 0.55:
            return (
                "Delivery Complaint / Backlash Spike",
                f"{row['complaint_share'] * 100:.0f}% delivery complaints vs peer median {row['peer_median_neg'] * 100:.0f}% negative",
            )
        if row["views"] >= row["peer_median_views"] * 2.5:
            return (
                "Viral Breakout Post",
                f"{row['views']:,} views ({row['views'] / max(row['peer_median_views'], 1):.1f}x peer median)",
            )
        if row["views"] <= row["peer_median_views"] * 0.45:
            return (
                "Engagement Collapse",
                f"{row['views']:,} views ({row['engagement_rate'] * 100:.2f}% eng vs {row['peer_median_eng'] * 100:.2f}% peer)",
            )
        return (
            "Multivariate Outlier",
            f"Engagement {row['engagement_rate'] * 100:.2f}% & negative {row['negative_share'] * 100:.0f}% diverge from peers",
        )

    anomalies = []
    for _, row in flagged.iterrows():
        atype, reason = classify_reason(row)
        anomalies.append(
            {
                "post_id": row["post_id"],
                "brand": row["brand"],
                "platform": row["platform"],
                "campaign": row["campaign"],
                "content_type": row["content_type"],
                "views": int(row["views"]),
                "likes": int(row["likes"]),
                "comments_count": int(row["comments_count"]),
                "shares": int(row["shares"]),
                "engagement_rate_pct": round(float(row["engagement_rate"] * 100), 2),
                "negative_share_pct": round(float(row["negative_share"] * 100), 1),
                "complaint_share_pct": round(float(row["complaint_share"] * 100), 1),
                "peer_median_views": int(row["peer_median_views"]),
                "peer_median_eng_pct": round(float(row["peer_median_eng"] * 100), 2),
                "anomaly_type": atype,
                "anomaly_score": round(float(row["anomaly_score"]), 4),
                "reason": reason,
                "record_type": row["record_type"],
            }
        )

    type_counts = pd.Series([a["anomaly_type"] for a in anomalies]).value_counts().to_dict()
    return {
        "summary": {
            "total_posts_scanned": int(len(df)),
            "flagged_anomalies": int(len(anomalies)),
            "breakdown": type_counts,
        },
        "anomalies": anomalies,
    }

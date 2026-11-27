"""FastAPI backend for Project 3 / Phase 3 (port 8003)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.db import (
    get_connection,
    ingest_publisher_videos,
    ingest_youtube_sentiment,
    init_db,
)
from backend.exporter import export_for_budget_optimizer
from backend.ml_pipeline import run_anomaly_detection, run_audience_clustering
from backend.qa_engine import answer_marketing_question

load_dotenv()

_ML_CACHE: dict = {}


def _invalidate_cache():
    _ML_CACHE.clear()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Pakistan Social Audience & Campaign Intelligence Engine",
    description="Project 3 / Phase 3 — Analyze Audience, Clusters, Anomalies & Marketing Q&A",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=2)


class SentimentIngestRequest(BaseModel):
    video_id: str = Field(..., min_length=4)
    campaign: Optional[str] = None
    video_url: Optional[str] = None
    comments: Optional[list[dict]] = None
    csv_path: Optional[str] = None


class PublisherSyncRequest(BaseModel):
    videos: Optional[list[dict]] = None
    publisher_url: Optional[str] = None


@app.get("/health")
def health():
    conn = get_connection()
    try:
        posts_n = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
        comments_n = conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
        products_n = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    finally:
        conn.close()
    return {
        "status": "ok",
        "project": "Project 3 / Phase 3",
        "service": "pakistan-social-audience-intelligence",
        "counts": {"products": products_n, "posts": posts_n, "comments": comments_n},
    }


@app.get("/api/overview")
def overview():
    conn = get_connection()
    try:
        counts = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM products) AS products,
                (SELECT COUNT(*) FROM posts) AS posts,
                (SELECT COUNT(*) FROM comments) AS comments
            """
        ).fetchone()
        brands = pd.read_sql_query(
            """
            SELECT brand, record_type, COUNT(*) AS posts, SUM(views) AS total_views
            FROM posts
            GROUP BY brand, record_type
            ORDER BY posts DESC
            """,
            conn,
        ).to_dict(orient="records")
        campaigns = pd.read_sql_query(
            """
            SELECT campaign, COUNT(*) AS posts, ROUND(AVG(views), 0) AS avg_views,
                   SUM(likes + comments_count + shares) AS engagements
            FROM posts
            GROUP BY campaign
            ORDER BY engagements DESC
            """,
            conn,
        ).to_dict(orient="records")
    finally:
        conn.close()
    return {"counts": dict(counts), "brands": brands, "campaigns": campaigns}


@app.get("/api/content-performance")
def content_performance(
    platform: Optional[str] = None,
    campaign: Optional[str] = None,
):
    """Answers Q1: Which content attracts attention?"""
    conn = get_connection()
    try:
        clauses = []
        params: list[str] = []
        if platform and platform != "All":
            clauses.append("platform = ?")
            params.append(platform)
        if campaign and campaign != "All":
            clauses.append("campaign = ?")
            params.append(campaign)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        by_content = pd.read_sql_query(
            f"""
            SELECT content_type,
                   COUNT(*) AS posts,
                   ROUND(AVG(views), 0) AS avg_views,
                   ROUND(AVG(likes), 0) AS avg_likes,
                   ROUND(AVG(comments_count), 1) AS avg_comments,
                   ROUND(AVG(shares), 1) AS avg_shares,
                   ROUND(AVG((likes + comments_count + shares) * 100.0 / MAX(views, 1)), 2) AS avg_engagement_pct
            FROM posts
            {where}
            GROUP BY content_type
            ORDER BY avg_views DESC
            """,
            conn,
            params=params,
        ).to_dict(orient="records")

        by_platform = pd.read_sql_query(
            f"""
            SELECT platform,
                   COUNT(*) AS posts,
                   ROUND(AVG(views), 0) AS avg_views,
                   ROUND(AVG((likes + comments_count + shares) * 100.0 / MAX(views, 1)), 2) AS avg_engagement_pct
            FROM posts
            {where}
            GROUP BY platform
            ORDER BY avg_views DESC
            """,
            conn,
            params=params,
        ).to_dict(orient="records")
    finally:
        conn.close()
    return {"by_content_type": by_content, "by_platform": by_platform}


@app.get("/api/audience-wants")
def audience_wants(
    language: Optional[str] = None,
    topic: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(default=40, ge=1, le=200),
):
    """Answers Q2: What does the audience want?"""
    conn = get_connection()
    try:
        topics = pd.read_sql_query(
            """
            SELECT topic,
                   COUNT(*) AS count,
                   ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM comments), 1) AS share_pct,
                   SUM(CASE WHEN sentiment = 'Positive' THEN 1 ELSE 0 END) AS positive,
                   SUM(CASE WHEN sentiment = 'Neutral' THEN 1 ELSE 0 END) AS neutral,
                   SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) AS negative
            FROM comments
            GROUP BY topic
            ORDER BY count DESC
            """,
            conn,
        ).to_dict(orient="records")

        languages = pd.read_sql_query(
            """
            SELECT language_type,
                   COUNT(*) AS count,
                   ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM comments), 1) AS share_pct
            FROM comments
            GROUP BY language_type
            ORDER BY count DESC
            """,
            conn,
        ).to_dict(orient="records")

        intents = pd.read_sql_query(
            """
            SELECT purchase_intent,
                   COUNT(*) AS count,
                   ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM comments), 1) AS share_pct
            FROM comments
            GROUP BY purchase_intent
            ORDER BY count DESC
            """,
            conn,
        ).to_dict(orient="records")

        clauses = []
        params: list = []
        if language and language != "All":
            clauses.append("c.language_type = ?")
            params.append(language)
        if topic and topic != "All":
            clauses.append("c.topic = ?")
            params.append(topic)
        if search:
            clauses.append("LOWER(c.comment_text) LIKE ?")
            params.append(f"%{search.lower()}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        samples = pd.read_sql_query(
            f"""
            SELECT c.post_id, p.platform, p.campaign, c.comment_text, c.language_type,
                   c.topic, c.sentiment, c.purchase_intent, c.record_type
            FROM comments c
            LEFT JOIN posts p ON c.post_id = p.post_id
            {where}
            ORDER BY c.id DESC
            LIMIT ?
            """,
            conn,
            params=params,
        ).to_dict(orient="records")
    finally:
        conn.close()

    return {
        "topics": topics,
        "languages": languages,
        "purchase_intents": intents,
        "sample_comments": samples,
    }


@app.get("/api/anomalies")
def anomalies(limit: int = Query(default=30, ge=5, le=100)):
    """Answers Q3: Which marketing patterns are unusual?"""
    if "anomalies" not in _ML_CACHE or _ML_CACHE.get("anomalies_limit") != limit:
        _ML_CACHE["anomalies"] = run_anomaly_detection(limit=limit)
        _ML_CACHE["anomalies_limit"] = limit
    return _ML_CACHE["anomalies"]


@app.get("/api/anomalies/{post_id}/comments")
def anomaly_post_comments(post_id: str, limit: int = Query(default=25, ge=1, le=100)):
    conn = get_connection()
    try:
        rows = pd.read_sql_query(
            """
            SELECT comment_text, language_type, topic, sentiment, purchase_intent
            FROM comments
            WHERE post_id = ?
            LIMIT ?
            """,
            conn,
            params=[post_id, limit],
        ).to_dict(orient="records")
    finally:
        conn.close()
    return {"post_id": post_id, "comments": rows}


@app.get("/api/clusters")
def clusters():
    """Answers Q4: Which audience needs should the brand address?"""
    if "clusters" not in _ML_CACHE:
        _ML_CACHE["clusters"] = run_audience_clustering()
    return _ML_CACHE["clusters"]


@app.get("/api/action-plan")
def action_plan():
    """Answers Q5: What should the marketing team do next?"""
    content = content_performance()["by_content_type"]
    wants = audience_wants(limit=5)
    anom = anomalies(limit=20)
    clust = clusters()

    top_content = content[0] if content else {"content_type": "Reel", "avg_views": 0}
    top_topic = wants["topics"][0] if wants["topics"] else {"topic": "Price inquiry", "share_pct": 0}
    complaint_topic = next(
        (t for t in wants["topics"] if t["topic"] == "Delivery complaint"),
        {"count": 0, "share_pct": 0},
    )

    actions = [
        {
            "pillar": "Content Strategy",
            "priority": "High",
            "evidence": (
                f"{top_content['content_type']} averages {int(top_content['avg_views']):,} views "
                f"({top_content.get('avg_engagement_pct', 0)}% engagement)."
            ),
            "recommendation": (
                "Allocate 65%+ of short-form production to Reels and Styling Videos demonstrating "
                "90/70 lawn drape, stitched fit, and Eid dupatta styling."
            ),
        },
        {
            "pillar": "Promotions & Pricing Clarity",
            "priority": "High",
            "evidence": (
                f"{top_topic['topic']} accounts for {top_topic['share_pct']}% of comments; "
                "Roman Urdu buyers frequently ask for transparent PKR prices and 11.11/12.12 deals."
            ),
            "recommendation": (
                "Pin unstitched & stitched PKR prices in captions/overlays and launch 48-hour "
                "early-access codes for Discount-Focused Commenters."
            ),
        },
        {
            "pillar": "Customer Service & Fulfillment",
            "priority": "Critical",
            "evidence": (
                f"{complaint_topic['count']} delivery-complaint comments detected; "
                f"{anom['summary'].get('flagged_anomalies', 0)} anomalous posts surfaced."
            ),
            "recommendation": (
                "Send automated WhatsApp courier tracking upon dispatch and publish Lahore/Karachi/Islamabad "
                "COD delivery cutoffs ahead of Eid and 11.11 sales."
            ),
        },
        {
            "pillar": "Campaign Testing & Budget Loop",
            "priority": "Medium-High",
            "evidence": (
                f"{len(clust['segments'])} distinct ML audience personas identified "
                f"(Silhouette = {clust['metrics'].get('silhouette_score')})."
            ),
            "recommendation": (
                "Export ad_budget_campaigns.csv + ecosystem_signals.json to Project 2 / Phase 4 "
                "and A/B test city-level creatives in Lahore and Karachi."
            ),
        },
    ]
    return {"actions": actions}


@app.get("/api/provenance")
def provenance():
    conn = get_connection()
    try:
        products_by_type = pd.read_sql_query(
            """
            SELECT record_type, data_source, source_url, collection_date, reuse_permission, COUNT(*) AS count
            FROM products
            GROUP BY record_type, data_source, source_url, collection_date, reuse_permission
            """,
            conn,
        ).to_dict(orient="records")
        posts_by_type = pd.read_sql_query(
            """
            SELECT record_type, data_source, source_url, collection_date, reuse_permission, COUNT(*) AS count
            FROM posts
            GROUP BY record_type, data_source, source_url, collection_date, reuse_permission
            """,
            conn,
        ).to_dict(orient="records")
        comments_by_type = pd.read_sql_query(
            """
            SELECT record_type, data_source, source_url, collection_date, reuse_permission, COUNT(*) AS count
            FROM comments
            GROUP BY record_type, data_source, source_url, collection_date, reuse_permission
            """,
            conn,
        ).to_dict(orient="records")
        catalog_preview = pd.read_sql_query(
            "SELECT * FROM products ORDER BY record_type, price_pkr DESC",
            conn,
        ).to_dict(orient="records")
    finally:
        conn.close()

    external_references = [
        {
            "name": "2026 Pakistani Fashion Brand Monitoring Paper",
            "scope": "10,602 social observations across 17 Pakistani fashion brands & 7 platforms",
            "role": "Benchmark calibration only (not redistributed row-by-row)",
            "url": "https://thesesjournal.com/",
            "collection_date": "2026-11-20",
            "reuse_permission": "Academic citation & aggregate calibration only",
        },
        {
            "name": "Open Data Pakistan E-Commerce Dataset",
            "scope": "~500,000 historical Pakistani e-commerce orders (transaction-only context, NOT social comments)",
            "role": "Transaction cadence & PKR discount/seasonal order context (11.11, 12.12, Eid)",
            "url": "https://opendata.com.pk/",
            "collection_date": "2026-11-20",
            "reuse_permission": "Open public dataset (transaction context only)",
        },
        {
            "name": "HuggingFace Osama-Ansar/pakistani-fashion-catalogue",
            "scope": "75 real product records across 5 Pakistani retailers (Breakout, Charcoal, Cougar, Engine, Outfitters) with PKR prices",
            "role": "Real reference product catalogue (record_type = reference)",
            "url": "https://huggingface.co/datasets/Osama-Ansar/pakistani-fashion-catalogue",
            "collection_date": "2026-11-27",
            "reuse_permission": "Public HuggingFace dataset (license: other; attribution retained)",
        },
    ]

    return {
        "external_references": external_references,
        "products_provenance": products_by_type,
        "posts_provenance": posts_by_type,
        "comments_provenance": comments_by_type,
        "products": catalog_preview,
    }


@app.post("/api/qa")
def marketing_qa(payload: QuestionRequest):
    try:
        return answer_marketing_question(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ingest/youtube-sentiment")
def ingest_sentiment(payload: SentimentIngestRequest):
    comments = payload.comments
    if not comments:
        csv_candidate = (
            Path(payload.csv_path)
            if payload.csv_path
            else Path(
                os.getenv(
                    "SENTIMENT_RESULTS_DIR",
                    str(Path(__file__).resolve().parents[2] / "Youtube sentiment analysis" / "results"),
                )
            )
            / "youtube_sentiment_results.csv"
        )
        if not csv_candidate.exists():
            raise HTTPException(status_code=404, detail=f"Sentiment CSV not found: {csv_candidate}")
        df = pd.read_csv(csv_candidate)
        comments = df.to_dict(orient="records")

    result = ingest_youtube_sentiment(
        comments,
        video_id=payload.video_id,
        campaign=payload.campaign,
        video_url=payload.video_url,
    )
    _invalidate_cache()
    return result


@app.post("/api/ingest/publisher-videos")
def ingest_from_publisher(payload: PublisherSyncRequest):
    videos = payload.videos
    if videos is None:
        pub_url = payload.publisher_url or os.getenv("PUBLISHER_API_URL", "http://localhost:8004")
        try:
            resp = httpx.get(f"{pub_url.rstrip('/')}/api/videos/published", timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
            videos = data.get("videos", [])
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"Could not reach Phase 1 Publisher at {pub_url}: {exc}"
            ) from exc

    res = ingest_publisher_videos(videos)
    _invalidate_cache()
    return res


@app.post("/api/export/ad-budget")
def export_ad_budget():
    res = export_for_budget_optimizer()
    return res


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("APP_PORT", "8003"))
    uvicorn.run("backend.app:app", host="127.0.0.1", port=port, reload=False)

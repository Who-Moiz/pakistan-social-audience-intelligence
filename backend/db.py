"""SQLite storage, schema initialization, and Phase 1/Phase 2 ingestion helpers."""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from backend.generate_data import DATA_DIR, D2C_BRAND, generate_all

DEFAULT_DB_PATH = DATA_DIR / "audience_intelligence.db"


def get_db_path() -> Path:
    db_url = os.getenv("DATABASE_URL", "").strip()
    if db_url.startswith("sqlite:///"):
        raw = db_url.replace("sqlite:///", "", 1)
        p = Path(raw)
        return p if p.is_absolute() else (Path(__file__).resolve().parents[1] / p).resolve()
    return DEFAULT_DB_PATH


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None, force_seed: bool = False) -> Path:
    target = db_path or get_db_path()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    products_csv = DATA_DIR / "products.csv"
    posts_csv = DATA_DIR / "posts.csv"
    comments_csv = DATA_DIR / "comments.csv"
    if not (products_csv.exists() and posts_csv.exists() and comments_csv.exists()):
        generate_all(DATA_DIR)

    conn = get_connection(target)
    try:
        # Handle seamless schema upgrade if an older local DB lacks reuse_permission.
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(products)").fetchall()
        }
        if existing_cols and "reuse_permission" not in existing_cols:
            conn.executescript(
                """
                DROP TABLE IF EXISTS comments;
                DROP TABLE IF EXISTS posts;
                DROP TABLE IF EXISTS products;
                """
            )
            force_seed = True

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                sku_code TEXT,
                title TEXT,
                brand TEXT,
                category TEXT,
                sub_category TEXT,
                fabric TEXT,
                piece_count TEXT,
                price_pkr REAL,
                sale_price_pkr REAL,
                city_focus TEXT,
                availability_status TEXT,
                record_type TEXT,
                data_source TEXT,
                source_url TEXT,
                collection_date TEXT,
                reuse_permission TEXT
            );

            CREATE TABLE IF NOT EXISTS posts (
                post_id TEXT PRIMARY KEY,
                brand TEXT,
                platform TEXT,
                campaign TEXT,
                content_type TEXT,
                product_category TEXT,
                likes INTEGER,
                comments_count INTEGER,
                shares INTEGER,
                views INTEGER,
                days_since_post INTEGER,
                record_type TEXT,
                data_source TEXT,
                source_url TEXT,
                collection_date TEXT,
                reuse_permission TEXT
            );

            CREATE TABLE IF NOT EXISTS comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id TEXT,
                comment_text TEXT,
                language_type TEXT,
                topic TEXT,
                sentiment TEXT,
                purchase_intent TEXT,
                record_type TEXT,
                data_source TEXT,
                source_url TEXT,
                collection_date TEXT,
                reuse_permission TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_posts_platform ON posts(platform);
            CREATE INDEX IF NOT EXISTS idx_posts_campaign ON posts(campaign);
            CREATE INDEX IF NOT EXISTS idx_posts_ctype ON posts(content_type);
            CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id);
            CREATE INDEX IF NOT EXISTS idx_comments_topic ON comments(topic);
            CREATE INDEX IF NOT EXISTS idx_comments_lang ON comments(language_type);
            """
        )

        existing_posts = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
        if existing_posts == 0 or force_seed:
            if force_seed:
                conn.execute("DELETE FROM comments")
                conn.execute("DELETE FROM posts")
                conn.execute("DELETE FROM products")

            pd.read_csv(products_csv).to_sql("products", conn, if_exists="append", index=False)
            pd.read_csv(posts_csv).to_sql("posts", conn, if_exists="append", index=False)
            pd.read_csv(comments_csv).to_sql("comments", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()
    return target


def classify_incoming_comment(text: str, sentiment: str = "Neutral") -> tuple[str, str, str]:
    """Infer language_type, topic, and purchase_intent for Phase 2 YouTube comments."""
    if re.search(r"[\u0600-\u06FF]", text):
        language = "Urdu"
    elif re.search(
        r"\b(bohat|zyada|kitne|mein|hogi|hai|kar|dein|kya|abhi|nahi|kapra|garmi|bata)\b",
        text.lower(),
    ):
        language = "Roman Urdu"
    else:
        language = "English"

    lower = text.lower()
    if any(k in lower for k in ("waiting", "delay", "still", "nahi mila", "return", "late")):
        topic = "Delivery complaint"
        intent = "Barrier/Complaint"
    elif any(k in lower for k in ("discount", "sale", "11.11", "12.12", "offer", "coupon")):
        topic = "Discounts"
        intent = "Possible inquiry"
    elif any(k in lower for k in ("price", "qeemat", "kitne", "expensive", "zyada", "قیمت")):
        topic = "Price inquiry"
        intent = "Barrier/Complaint" if sentiment == "Negative" else "Possible inquiry"
    elif any(k in lower for k in ("delivery", "cod", "shipping", "courier", "ڈیلیوری")):
        topic = "Delivery"
        intent = "High intent" if "cod" in lower else "Possible inquiry"
    elif any(k in lower for k in ("available", "stock", "karachi", "lahore", "islamabad", "restock")):
        topic = "Availability"
        intent = "Possible inquiry"
    elif any(k in lower for k in ("size", "medium", "large", "small", "xl", "length", "سائز")):
        topic = "Sizing"
        intent = "Possible inquiry"
    elif any(k in lower for k in ("fabric", "lawn", "kapra", "dupatta", "stitch", "embroidery", "کپڑ")):
        topic = "Fabric quality"
        intent = "High intent" if sentiment == "Positive" else "Browsing"
    elif any(k in lower for k in ("order", "inbox", "buy", "whatsapp", "want", "آرڈر")):
        topic = "Purchase interest"
        intent = "High intent"
    else:
        topic = "Fabric quality" if sentiment == "Positive" else "Price inquiry"
        intent = "High intent" if sentiment == "Positive" else "Browsing"

    return language, topic, intent


def ingest_youtube_sentiment(
    comments: list[dict],
    *,
    video_id: str,
    campaign: str | None = None,
    video_url: str | None = None,
    db_path: Path | None = None,
) -> dict:
    """Ingest YouTube sentiment records exported by Project 1 / Phase 2."""
    if not comments:
        raise ValueError("No comments provided for ingestion.")

    conn = get_connection(db_path)
    try:
        post_id = f"YT-{video_id}"
        camp_label = campaign or "Eid Collection"
        today = date.today().isoformat()
        src_url = video_url or f"https://www.youtube.com/watch?v={video_id}"

        conn.execute(
            """
            INSERT OR REPLACE INTO posts (
                post_id, brand, platform, campaign, content_type, product_category,
                likes, comments_count, shares, views, days_since_post,
                record_type, data_source, source_url, collection_date, reuse_permission
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                post_id,
                D2C_BRAND,
                "YouTube",
                camp_label,
                "Styling Video",
                "Lawn suit",
                max(45, len(comments) // 2),
                len(comments),
                max(12, len(comments) // 6),
                max(1500, len(comments) * 28),
                3,
                "youtube_ingested",
                "Project 1 / Phase 2 YouTube Sentiment",
                src_url,
                today,
                "YouTube Data API v3 public comment ingestion (user-triggered)",
            ),
        )

        conn.execute("DELETE FROM comments WHERE post_id = ?", (post_id,))
        to_insert = []
        for item in comments:
            text = str(item.get("comment") or item.get("comment_text") or "").strip()
            if not text:
                continue
            sentiment = str(item.get("sentiment") or "Neutral")
            if sentiment not in ("Positive", "Neutral", "Negative"):
                sentiment = "Neutral"
            lang, topic, intent = classify_incoming_comment(text, sentiment)
            to_insert.append(
                (
                    post_id,
                    text,
                    lang,
                    topic,
                    sentiment,
                    intent,
                    "youtube_ingested",
                    "Project 1 / Phase 2 YouTube Sentiment",
                    src_url,
                    today,
                    "YouTube Data API v3 public comment ingestion",
                )
            )

        conn.executemany(
            """
            INSERT INTO comments (
                post_id, comment_text, language_type, topic, sentiment, purchase_intent,
                record_type, data_source, source_url, collection_date, reuse_permission
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            to_insert,
        )
        conn.commit()
        return {"post_id": post_id, "video_id": video_id, "ingested_comments": len(to_insert)}
    finally:
        conn.close()


def ingest_publisher_videos(videos: list[dict], db_path: Path | None = None) -> dict:
    """Register published YouTube videos & products from Project 4 / Phase 1."""
    conn = get_connection(db_path)
    inserted_products = 0
    inserted_posts = 0
    try:
        today = date.today().isoformat()
        for v in videos:
            vid = v.get("youtube_video_id") or f"JOB-{v.get('job_id', '0')}"
            pid = v.get("product_id") or f"PUB-{vid}"
            post_id = f"YT-{vid}"
            conn.execute(
                """
                INSERT OR IGNORE INTO products (
                    product_id, sku_code, title, brand, category, sub_category,
                    fabric, piece_count, price_pkr, sale_price_pkr, city_focus,
                    availability_status, record_type, data_source, source_url,
                    collection_date, reuse_permission
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(pid),
                    str(v.get("sku_code") or pid),
                    str(v.get("product_name") or v.get("title") or "Published Lawn Suit"),
                    D2C_BRAND,
                    "Lawn suit",
                    str(v.get("campaign") or "Eid Collection"),
                    str(v.get("fabric") or "90/70 Lawn"),
                    str(v.get("piece_count") or "3-Piece"),
                    float(v.get("price_pkr") or 5500.0),
                    float(v.get("sale_price_pkr") or v.get("price_pkr") or 4950.0),
                    str(v.get("target_city") or "Lahore"),
                    "In Stock",
                    "publisher_synced",
                    "Project 4 / Phase 1 Video Publisher",
                    str(v.get("youtube_url") or ""),
                    today,
                    "Internal ecosystem sync from Project 4 / Phase 1",
                ),
            )
            inserted_products += 1

            conn.execute(
                """
                INSERT OR IGNORE INTO posts (
                    post_id, brand, platform, campaign, content_type, product_category,
                    likes, comments_count, shares, views, days_since_post,
                    record_type, data_source, source_url, collection_date, reuse_permission
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    D2C_BRAND,
                    "YouTube",
                    str(v.get("campaign") or "Eid Collection"),
                    "Styling Video",
                    "Lawn suit",
                    120,
                    18,
                    24,
                    3800,
                    1,
                    "publisher_synced",
                    "Project 4 / Phase 1 Video Publisher",
                    str(v.get("youtube_url") or ""),
                    today,
                    "Internal ecosystem sync from Project 4 / Phase 1",
                ),
            )
            inserted_posts += 1
        conn.commit()
        return {"synced_products": inserted_products, "synced_posts": inserted_posts}
    finally:
        conn.close()

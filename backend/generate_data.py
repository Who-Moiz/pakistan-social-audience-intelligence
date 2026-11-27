"""Deterministic generator for Pakistani lawn suit reference + simulated social datasets."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

PLATFORMS = ["Instagram", "TikTok", "Facebook", "YouTube"]
CAMPAIGNS = ["Eid Collection", "11.11 Sale", "12.12 Sale", "Summer Lawn"]
CONTENT_TYPES = [
    "Reel",
    "Product Photo",
    "Influencer Post",
    "Styling Video",
    "Sale Announcement",
    "Eid Campaign",
]
REFERENCE_BRANDS = ["Sapphire", "Khaadi", "Gul Ahmed"]
D2C_BRAND = "ZariLoom Lahore"
CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad"]

COMMENT_TEMPLATES = {
    "Price inquiry": [
        ("English", "Neutral", "Possible inquiry", "Price please?"),
        ("English", "Neutral", "Possible inquiry", "How much is the 3-piece unstitched lawn suit?"),
        ("English", "Negative", "Barrier/Complaint", "Price seems high for printed lawn."),
        ("Roman Urdu", "Neutral", "Possible inquiry", "Is suit ki price kya hai?"),
        ("Roman Urdu", "Negative", "Barrier/Complaint", "Price bohat zyada hai."),
        ("Roman Urdu", "Neutral", "Possible inquiry", "3 piece stitched ki price bata dein please."),
        ("Urdu", "Neutral", "Possible inquiry", "اس لان سوٹ کی قیمت کیا ہے؟"),
        ("Urdu", "Negative", "Barrier/Complaint", "قیمت تھوڑی زیادہ ہے۔"),
    ],
    "Discounts": [
        ("English", "Positive", "Possible inquiry", "Any discount on this suit?"),
        ("English", "Positive", "High intent", "Waiting for 11.11 Sale markdown to order two."),
        ("English", "Neutral", "Possible inquiry", "Is there a bundle offer for Eid Collection?"),
        ("Roman Urdu", "Neutral", "Possible inquiry", "12.12 sale par kitna discount milega?"),
        ("Roman Urdu", "Positive", "Possible inquiry", "Card discount ya coupon code available hai?"),
        ("Urdu", "Neutral", "Possible inquiry", "کیا اس پر عید ڈسکاؤنٹ دستیاب ہے؟"),
    ],
    "Delivery": [
        ("English", "Neutral", "Possible inquiry", "How many days does delivery take to Lahore?"),
        ("English", "Positive", "High intent", "Do you offer Cash on Delivery in Islamabad?"),
        ("Roman Urdu", "Neutral", "Possible inquiry", "Delivery kitne din mein hogi?"),
        ("Roman Urdu", "Neutral", "Possible inquiry", "Karachi mein COD charges kitne hain?"),
        ("Urdu", "Neutral", "Possible inquiry", "ڈیلیوری کتنے دن میں ہوگی؟"),
        ("Urdu", "Positive", "High intent", "لاہور میں کیش آن ڈیلیوری دستیاب ہے؟"),
    ],
    "Delivery complaint": [
        ("English", "Negative", "Barrier/Complaint", "Ordered last week, still waiting."),
        ("English", "Negative", "Barrier/Complaint", "Courier delay on my 11.11 parcel, no tracking reply."),
        ("Roman Urdu", "Negative", "Barrier/Complaint", "Order kiye hue 8 din ho gaye, abhi tak receive nahi hua."),
        ("Roman Urdu", "Negative", "Barrier/Complaint", "Rider ne call nahi ki aur parcel return mark kar diya."),
        ("Urdu", "Negative", "Barrier/Complaint", "آرڈر کیے ہوئے ایک ہفتہ ہو گیا ابھی تک نہیں ملا۔"),
    ],
    "Availability": [
        ("English", "Neutral", "Possible inquiry", "Is this available in Karachi?"),
        ("English", "Negative", "Barrier/Complaint", "The mint green shade went out of stock too fast."),
        ("Roman Urdu", "Neutral", "Possible inquiry", "Lahore Gulberg outlet par available hai?"),
        ("Roman Urdu", "Neutral", "Possible inquiry", "Restock kab tak hoga yeh design?"),
        ("Urdu", "Neutral", "Possible inquiry", "کیا یہ ڈیزائن کراچی میں دستیاب ہے؟"),
    ],
    "Sizing": [
        ("English", "Neutral", "Possible inquiry", "Do you have size XL in stitched pret?"),
        ("English", "Neutral", "Possible inquiry", "Please share exact shirt length and chest chart."),
        ("Roman Urdu", "Neutral", "Possible inquiry", "Medium size ki measurement bata dein."),
        ("Roman Urdu", "Negative", "Barrier/Complaint", "Stitched small ki sleeves thori tight hoti hain."),
        ("Urdu", "Neutral", "Possible inquiry", "اسٹچڈ سوٹ میں میڈیم اور لارج سائز دستیاب ہیں؟"),
    ],
    "Fabric quality": [
        ("English", "Positive", "Browsing", "Swiss voile dupatta and 90/70 lawn look super airy!"),
        ("English", "Positive", "High intent", "Does the embroidery fade after washing? Looks premium."),
        ("Roman Urdu", "Positive", "Browsing", "Kapra garmi ke liye bohat soft aur breathable lag raha hai."),
        ("Roman Urdu", "Neutral", "Possible inquiry", "Dupatta chiffon ka hai ya organza ka?"),
        ("Urdu", "Positive", "Browsing", "کپڑے کی کوالٹی بہت عمدہ اور گرمیوں کے لیے بہترین لگ رہی ہے۔"),
    ],
    "Purchase interest": [
        ("English", "Positive", "High intent", "Need this for Eid morning! Ordering right now."),
        ("English", "Positive", "High intent", "Just placed my order for 2 unstitched lawn suits."),
        ("Roman Urdu", "Positive", "High intent", "Inbox me details send kar dein."),
        ("Roman Urdu", "Positive", "High intent", "Order book karwana hai, WhatsApp number share karein."),
        ("Urdu", "Positive", "High intent", "مجھے یہ سوٹ آرڈر کرنا ہے، لنک بھیج دیں۔"),
    ],
}

TOPICS = list(COMMENT_TEMPLATES.keys())

PRODUCT_CATALOG_SPECS = [
    ("ZariLoom Lahore", "simulated", "ZariLoom-D2C-Catalog", "https://zariloom.pk/collections/lawn", [
        ("ZL-EID-01", "Meherbaan Embroidered Chiffon Dupatta Lawn", "Eid Collection", "Swiss Lawn", "3-Piece Unstitched", 6450, 5490, "Lahore", "In Stock"),
        ("ZL-EID-02", "Noorani Chikankari Festive Lawn Suit", "Eid Collection", "Schiffli Lawn", "3-Piece Stitched", 8950, 7600, "Karachi", "In Stock"),
        ("ZL-EID-03", "Gulbahar Paste-Printed Eid Pret", "Eid Collection", "Jacquard Lawn", "3-Piece Stitched", 7800, 6800, "Islamabad", "Low Stock"),
        ("ZL-EID-04", "Chashm-e-Rahat Organza Accent Lawn", "Eid Collection", "90/70 Combed Lawn", "3-Piece Unstitched", 6990, 5950, "Lahore", "In Stock"),
        ("ZL-SUM-01", "Dhoop Kinara Floral 2-Piece Co-ord", "Summer Lawn", "Printed Lawn", "2-Piece Stitched", 4250, 3850, "Karachi", "In Stock"),
        ("ZL-SUM-02", "Bagh-e-Jinnah Pastel Everyday Lawn", "Summer Lawn", "90/70 Lawn", "3-Piece Unstitched", 3990, 3590, "Lahore", "In Stock"),
        ("ZL-SUM-03", "Sadaf Breeze Block-Print Kurti Set", "Summer Lawn", "Cambric Lawn", "2-Piece Unstitched", 3450, 3100, "Faisalabad", "In Stock"),
        ("ZL-SUM-04", "Roohi Botanical Digital Lawn", "Summer Lawn", "Voile Dupatta Lawn", "3-Piece Unstitched", 4850, 4350, "Rawalpindi", "In Stock"),
        ("ZL-1111-01", "Zeenat Flash-Drop Embroidered Lawn", "11.11 Sale", "Embroidered Lawn", "3-Piece Unstitched", 5900, 4130, "Karachi", "In Stock"),
        ("ZL-1111-02", "Ambar Teal Monsoon Lawn Edition", "11.11 Sale", "Printed Lawn", "3-Piece Unstitched", 4600, 3220, "Lahore", "Low Stock"),
        ("ZL-1111-03", "Haya Solid Tie-Dye Pret Suit", "11.11 Sale", "Slub Lawn", "2-Piece Stitched", 4400, 3080, "Islamabad", "In Stock"),
        ("ZL-1111-04", "Shalimar Ivory Mirror-Work Lawn", "11.11 Sale", "Chikankari Lawn", "3-Piece Stitched", 7500, 5250, "Lahore", "Out of Stock"),
        ("ZL-1212-01", "Suhana Crimson Winter-Clearance Lawn", "12.12 Sale", "90/70 Lawn", "3-Piece Unstitched", 5200, 3380, "Lahore", "In Stock"),
        ("ZL-1212-02", "Kohinoor Gold Foil Festive Lawn", "12.12 Sale", "Foil Lawn", "3-Piece Stitched", 8200, 5330, "Karachi", "In Stock"),
        ("ZL-1212-03", "Fiza Mint Everyday 2-Piece Lawn", "12.12 Sale", "Printed Lawn", "2-Piece Unstitched", 3600, 2340, "Faisalabad", "In Stock"),
        ("ZL-1212-04", "Mahrukh Lavender Signature Lawn", "12.12 Sale", "Swiss Voile Lawn", "3-Piece Unstitched", 6100, 3965, "Rawalpindi", "In Stock"),
    ]),
    ("Sapphire", "reference", "Osama-Ansar/pakistani-fashion-catalogue", "https://github.com/Osama-Ansar/pakistani-fashion-catalogue", [
        ("SAP-REF-01", "Sapphire Daily Unstitched Printed Lawn Vol II", "Summer Lawn", "Printed Lawn", "3-Piece Unstitched", 4590, 4590, "Lahore", "In Stock"),
        ("SAP-REF-02", "Sapphire Eid Luxury Jacquard Lawn", "Eid Collection", "Jacquard Lawn", "3-Piece Stitched", 9990, 9990, "Karachi", "In Stock"),
        ("SAP-REF-03", "Sapphire Intermix 2-Piece Shirt Trouser", "11.11 Sale", "Cambric Lawn", "2-Piece Unstitched", 3790, 2990, "Islamabad", "In Stock"),
        ("SAP-REF-04", "Sapphire West-Inspired Lawn Kurta", "12.12 Sale", "Slub Lawn", "2-Piece Stitched", 4990, 3490, "Lahore", "In Stock"),
    ]),
    ("Khaadi", "reference", "Osama-Ansar/pakistani-fashion-catalogue", "https://github.com/Osama-Ansar/pakistani-fashion-catalogue", [
        ("KHD-REF-01", "Khaadi Signature Floral Unstitched Lawn", "Summer Lawn", "Printed Lawn", "3-Piece Unstitched", 4800, 4800, "Karachi", "In Stock"),
        ("KHD-REF-02", "Khaadi Festive Eid Embroidered Pret", "Eid Collection", "Embroidered Lawn", "3-Piece Stitched", 10500, 10500, "Lahore", "In Stock"),
        ("KHD-REF-03", "Khaadi Fabrics Classic 2-Piece Set", "11.11 Sale", "Voile Lawn", "2-Piece Unstitched", 3900, 3120, "Rawalpindi", "In Stock"),
        ("KHD-REF-04", "Khaadi End-of-Season Lawn Special", "12.12 Sale", "90/70 Lawn", "3-Piece Unstitched", 5400, 3780, "Islamabad", "In Stock"),
    ]),
    ("Gul Ahmed", "reference", "Osama-Ansar/pakistani-fashion-catalogue", "https://github.com/Osama-Ansar/pakistani-fashion-catalogue", [
        ("GUL-REF-01", "Gul Ahmed Chunri Classic Lawn", "Summer Lawn", "90/70 Lawn", "3-Piece Unstitched", 5250, 5250, "Karachi", "In Stock"),
        ("GUL-REF-02", "Gul Ahmed Tribute Eid Chikankari Lawn", "Eid Collection", "Chikankari Lawn", "3-Piece Unstitched", 7950, 7950, "Lahore", "In Stock"),
        ("GUL-REF-03", "Gul Ahmed 11.11 Flash Lawn Trio", "11.11 Sale", "Printed Lawn", "3-Piece Unstitched", 4650, 3490, "Faisalabad", "In Stock"),
        ("GUL-REF-04", "Gul Ahmed Festive Lacquer Lawn", "12.12 Sale", "Foil Lawn", "3-Piece Stitched", 8500, 5950, "Lahore", "In Stock"),
    ]),
]


def generate_products(collection_date: str = "2026-11-20") -> pd.DataFrame:
    rows = []
    idx = 1
    for brand, rec_type, source, url, items in PRODUCT_CATALOG_SPECS:
        for sku, title, campaign, fabric, piece_count, price_pkr, sale_pkr, city, avail in items:
            rows.append(
                {
                    "product_id": f"PK-LAWN-{idx:03d}",
                    "sku_code": sku,
                    "title": title,
                    "brand": brand,
                    "category": "Lawn suit",
                    "sub_category": campaign,
                    "fabric": fabric,
                    "piece_count": piece_count,
                    "price_pkr": float(price_pkr),
                    "sale_price_pkr": float(sale_pkr),
                    "city_focus": city,
                    "availability_status": avail,
                    "record_type": rec_type,
                    "data_source": source,
                    "source_url": url,
                    "collection_date": collection_date,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def generate_posts(
    n_posts: int = 3200,
    seed: int = 42,
    collection_date: str = "2026-11-20",
) -> pd.DataFrame:
    if not (2500 <= n_posts <= 4000):
        raise ValueError("n_posts must be between 2500 and 4000 per ecosystem spec.")
    rng = np.random.default_rng(seed)

    # Multipliers encode domain behavior: Reels & Styling Videos attract higher views/shares.
    content_view_mult = {
        "Reel": 2.35,
        "Styling Video": 1.85,
        "Eid Campaign": 1.70,
        "Influencer Post": 1.55,
        "Sale Announcement": 1.15,
        "Product Photo": 0.72,
    }
    platform_view_mult = {
        "TikTok": 1.90,
        "Instagram": 1.35,
        "YouTube": 1.25,
        "Facebook": 0.85,
    }
    platform_eng_mult = {
        "Instagram": 1.25,
        "TikTok": 1.18,
        "YouTube": 0.92,
        "Facebook": 0.78,
    }

    brands = rng.choice(
        [D2C_BRAND, *REFERENCE_BRANDS],
        size=n_posts,
        p=[0.74, 0.10, 0.09, 0.07],
    )
    platforms = rng.choice(PLATFORMS, size=n_posts, p=[0.40, 0.28, 0.20, 0.12])
    campaigns = rng.choice(CAMPAIGNS, size=n_posts, p=[0.32, 0.24, 0.22, 0.22])
    content_types = rng.choice(CONTENT_TYPES, size=n_posts, p=[0.24, 0.22, 0.16, 0.15, 0.13, 0.10])
    days_since_post = rng.integers(1, 180, size=n_posts)

    anomaly_flags = np.zeros(n_posts, dtype=int)
    # 1 = viral breakout, 2 = engagement collapse, 3 = complaint storm
    viral_idx = rng.choice(n_posts, size=18, replace=False)
    remaining = np.setdiff1d(np.arange(n_posts), viral_idx)
    drop_idx = rng.choice(remaining, size=14, replace=False)
    remaining = np.setdiff1d(remaining, drop_idx)
    storm_idx = rng.choice(remaining, size=18, replace=False)
    anomaly_flags[viral_idx] = 1
    anomaly_flags[drop_idx] = 2
    anomaly_flags[storm_idx] = 3

    rows = []
    for i in range(n_posts):
        brand = str(brands[i])
        platform = str(platforms[i])
        campaign = str(campaigns[i])
        ctype = str(content_types[i])
        days = int(days_since_post[i])

        base_views = rng.lognormal(mean=8.9, sigma=0.35)
        views = base_views * content_view_mult[ctype] * platform_view_mult[platform]
        if campaign == "Eid Collection":
            views *= 1.22
        if brand != D2C_BRAND:
            views *= 1.35

        eng_rate = rng.uniform(0.025, 0.062) * platform_eng_mult[platform]
        if ctype in ("Reel", "Styling Video", "Eid Campaign"):
            eng_rate *= 1.28
        elif ctype == "Sale Announcement":
            eng_rate *= 1.05
        elif ctype == "Product Photo":
            eng_rate *= 0.80

        if anomaly_flags[i] == 1:
            views *= rng.uniform(4.8, 7.5)
            eng_rate *= rng.uniform(1.8, 2.5)
        elif anomaly_flags[i] == 2:
            views *= rng.uniform(0.18, 0.35)
            eng_rate *= rng.uniform(0.20, 0.40)
        elif anomaly_flags[i] == 3:
            eng_rate *= rng.uniform(1.4, 1.9)

        views_int = max(250, int(round(views)))
        likes = max(5, int(round(views_int * eng_rate * rng.uniform(0.68, 0.78))))
        comments_cnt = max(2, int(round(views_int * eng_rate * rng.uniform(0.10, 0.22))))
        if anomaly_flags[i] == 3:
            comments_cnt = max(comments_cnt, int(round(likes * rng.uniform(0.85, 1.4))))
        shares = max(1, int(round(views_int * eng_rate * rng.uniform(0.08, 0.16))))

        is_ref = brand != D2C_BRAND
        rows.append(
            {
                "post_id": f"POST-{i + 1:05d}",
                "brand": brand,
                "platform": platform,
                "campaign": campaign,
                "content_type": ctype,
                "product_category": "Lawn suit",
                "likes": likes,
                "comments_count": comments_cnt,
                "shares": shares,
                "views": views_int,
                "days_since_post": days,
                "record_type": "reference" if is_ref else "simulated",
                "data_source": (
                    "Public Retail Benchmark Context" if is_ref else "ZariLoom Lahore Simulator"
                ),
                "source_url": (
                    "https://github.com/Osama-Ansar/pakistani-fashion-catalogue"
                    if is_ref
                    else "https://zariloom.pk/campaigns"
                ),
                "collection_date": collection_date,
                "_anomaly_seed": int(anomaly_flags[i]),
            }
        )
    return pd.DataFrame(rows)


def generate_comments(
    posts_df: pd.DataFrame,
    n_comments: int = 12000,
    seed: int = 42,
    collection_date: str = "2026-11-20",
) -> pd.DataFrame:
    if n_comments < 10_000:
        raise ValueError("n_comments must be at least 10,000 per ecosystem spec.")
    rng = np.random.default_rng(seed)

    post_ids = posts_df["post_id"].to_numpy()
    campaigns = posts_df["campaign"].to_numpy()
    ctypes = posts_df["content_type"].to_numpy()
    record_types = posts_df["record_type"].to_numpy()
    anomaly_seed = (
        posts_df["_anomaly_seed"].to_numpy()
        if "_anomaly_seed" in posts_df.columns
        else np.zeros(len(posts_df), dtype=int)
    )

    # Ensure complaint-storm posts receive concentrated comment clusters so anomaly detection catches them.
    storm_positions = np.where(anomaly_seed == 3)[0]
    weights = np.ones(len(posts_df), dtype=float)
    weights[storm_positions] = 14.0
    weights /= weights.sum()

    selected_indices = rng.choice(len(posts_df), size=n_comments, p=weights)

    base_topic_probs = {
        "Price inquiry": 0.21,
        "Discounts": 0.16,
        "Delivery": 0.13,
        "Delivery complaint": 0.08,
        "Availability": 0.13,
        "Sizing": 0.09,
        "Fabric quality": 0.10,
        "Purchase interest": 0.10,
    }

    rows = []
    for idx in selected_indices:
        camp = str(campaigns[idx])
        ctype = str(ctypes[idx])
        aseed = int(anomaly_seed[idx])

        p_map = base_topic_probs.copy()
        if aseed == 3:
            p_map = {
                "Delivery complaint": 0.62,
                "Delivery": 0.14,
                "Price inquiry": 0.08,
                "Discounts": 0.05,
                "Availability": 0.05,
                "Sizing": 0.02,
                "Fabric quality": 0.02,
                "Purchase interest": 0.02,
            }
        elif camp in ("11.11 Sale", "12.12 Sale") or ctype == "Sale Announcement":
            p_map["Discounts"] += 0.14
            p_map["Price inquiry"] += 0.05
            p_map["Purchase interest"] += 0.03
        elif camp == "Eid Collection" or ctype in ("Reel", "Styling Video", "Eid Campaign"):
            p_map["Purchase interest"] += 0.09
            p_map["Fabric quality"] += 0.05
            p_map["Availability"] += 0.04

        probs = np.array([p_map[t] for t in TOPICS], dtype=float)
        probs /= probs.sum()
        topic = str(rng.choice(TOPICS, p=probs))

        choices = COMMENT_TEMPLATES[topic]
        lang, sentiment, intent, text = choices[int(rng.integers(0, len(choices)))]

        # Add light natural city/campaign variations while keeping literal template phrases common.
        if rng.random() < 0.25 and lang in ("English", "Roman Urdu"):
            city = str(rng.choice(CITIES))
            if "Karachi" not in text and "Lahore" not in text and "Islamabad" not in text:
                text = f"{text} ({city})"

        is_ref = str(record_types[idx]) == "reference"
        rows.append(
            {
                "post_id": str(post_ids[idx]),
                "comment_text": text,
                "language_type": lang,
                "topic": topic,
                "sentiment": sentiment,
                "purchase_intent": intent,
                "record_type": "reference" if is_ref else "simulated",
                "data_source": (
                    "Public Retail Benchmark Context" if is_ref else "ZariLoom Lahore Simulator"
                ),
                "source_url": (
                    "https://github.com/Osama-Ansar/pakistani-fashion-catalogue"
                    if is_ref
                    else "https://zariloom.pk/campaigns"
                ),
                "collection_date": collection_date,
            }
        )

    return pd.DataFrame(rows)


def generate_all(output_dir: Path = DATA_DIR, n_posts: int = 3200, n_comments: int = 12000) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    today = date(2026, 11, 20).isoformat()

    products_df = generate_products(collection_date=today)
    posts_with_seed = generate_posts(n_posts=n_posts, collection_date=today)
    comments_df = generate_comments(posts_with_seed, n_comments=n_comments, collection_date=today)

    # Strip internal simulation seed column before persisting CSV contract.
    posts_df = posts_with_seed.drop(columns=["_anomaly_seed"])

    # Sync post comments_count lightly to reflect >= linked comment count where needed.
    linked_counts = comments_df.groupby("post_id").size().rename("linked_cnt")
    posts_df = posts_df.merge(linked_counts, on="post_id", how="left")
    posts_df["linked_cnt"] = posts_df["linked_cnt"].fillna(0).astype(int)
    posts_df["comments_count"] = np.maximum(posts_df["comments_count"], posts_df["linked_cnt"])
    posts_df = posts_df.drop(columns=["linked_cnt"])

    products_path = output_dir / "products.csv"
    posts_path = output_dir / "posts.csv"
    comments_path = output_dir / "comments.csv"

    products_df.to_csv(products_path, index=False, encoding="utf-8-sig")
    posts_df.to_csv(posts_path, index=False, encoding="utf-8-sig")
    comments_df.to_csv(comments_path, index=False, encoding="utf-8-sig")

    return {
        "products": len(products_df),
        "posts": len(posts_df),
        "comments": len(comments_df),
        "products_csv": str(products_path),
        "posts_csv": str(posts_path),
        "comments_csv": str(comments_path),
    }


if __name__ == "__main__":
    summary = generate_all()
    print(f"Generated ecosystem datasets: {summary}")

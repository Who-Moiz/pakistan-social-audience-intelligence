# Data Provenance & Attribution

> **Project 3 / Phase 3 — Pakistan Social Audience & Campaign Intelligence Engine**

Transparency between **reference records** and **simulated engagement data** is enforced across both the CSV schemas (`record_type`, `data_source`, `source_url`, `collection_date`) and the **Data Provenance** tab inside the web application.

## 1. Reference Product Catalogue (`data/products.csv`)

- **Schema Inspiration:** Modeled on the public `Osama-Ansar/pakistani-fashion-catalogue` structure (`product_id`, `sku_code`, `title`, `brand`, `category`, `sub_category`, `fabric`, `piece_count`, `price_pkr`, `sale_price_pkr`, `city_focus`, `availability_status`).
- **Record Type:** `reference` for catalog SKU templates & public retailer price-tier context (**Sapphire**, **Khaadi**, **Gul Ahmed** benchmark ranges in PKR), and `simulated` for the Lahore-based D2C flagship brand **ZariLoom Lahore**.
- **Source URL:** `https://github.com/Osama-Ansar/pakistani-fashion-catalogue` (schema & category benchmark reference).

## 2. Social Posts (`data/posts.csv` — 3,200 rows)

- **Reference Rows (`record_type = "reference"`):** Public brand benchmark context rows reflecting campaign cadences and content mixes (`Reel`, `Product Photo`, `Influencer Post`, `Styling Video`, `Sale Announcement`, `Eid Campaign`) for Pakistani women's lawn retail brands (`Sapphire`, `Khaadi`, `Gul Ahmed`).
- **Simulated Rows (`record_type = "simulated"`):** Synthetic campaign engagement telemetry for **ZariLoom Lahore** across `Instagram`, `TikTok`, `Facebook`, and `YouTube` for `Eid Collection`, `11.11 Sale`, `12.12 Sale`, and `Summer Lawn`, including controlled statistical anomalies (viral Reels, delivery-complaint spikes, engagement drops) for validating anomaly detection.

## 3. Bilingual & Trilingual Audience Comments (`data/comments.csv` — 12,000+ rows)

- **Languages:** `English`, `Roman Urdu`, and `Urdu` (Nastaliq/Unicode script).
- **Record Types:**
  - `simulated`: Seeded synthetic customer comments aligned to each post's campaign, platform, and anomaly profile.
  - `youtube_ingested` / `live_sentiment`: Real or dry-run YouTube comments ingested from **Project 1 / Phase 2 (`youtube-comment-sentiment-analysis`)** (`youtube_sentiment_results.csv` + `sentiment_summary.json`).

## 4. Downstream Campaign Export (`exports/ad_budget_campaigns.csv`)

- Aggregated and projected into the strict 12-column schema required by **Project 2 / Phase 4 (`digital-advertising-budget-optimizer`)**:
  `date,campaign,platform,impressions,clicks,spend,conversions,revenue,age,gender,city,device`.
- Note that `Instagram`, `TikTok`, `Facebook`, `YouTube`, and `Google` channel figures represent simulated D2C attribution projections derived from post/comment performance and must not be treated as live ad-account billing data.

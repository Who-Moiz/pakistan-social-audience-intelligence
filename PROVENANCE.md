# Data Provenance & Attribution

> **Project 3 / Phase 3 — Pakistan Social Audience & Campaign Intelligence Engine**

Every row across `data/products.csv`, `data/posts.csv`, and `data/comments.csv` carries explicit provenance metadata (`record_type`, `data_source`, `source_url`, `collection_date`, `reuse_permission`) and is surfaced inside the **Data Provenance** tab of the React web app. Real reference catalogue records (`record_type = "reference"`) are strictly separated from simulated social engagement and comment rows (`record_type = "simulated"`).

---

## 1. Academic & Open Public References

| Reference | Scope & Context | URL | Collection / Citation Date | Reuse Permission Note |
|---|---|---|---|---|
| **2026 Pakistani Fashion Brand Monitoring Paper** | `10,602` social observations across `17` Pakistani fashion brands and `7` social platforms | https://thesesjournal.com/ | `2026-11-20` | Academic citation & aggregate statistical calibration only — raw posts are not redistributed; used to calibrate synthetic platform & content-format multipliers alongside Sapphire, Khaadi, and Gul Ahmed benchmark context. |
| **Open Data Pakistan E-Commerce Dataset** | `~500,000` historical Pakistani e-commerce orders (**transaction-only context, NOT social media comments**) | https://opendata.com.pk/ | `2026-11-20` | Open public dataset — strictly order/transaction-level context informing PKR order values and `11.11` / `12.12` / `Eid Collection` seasonal spikes; never represented as social comments. |
| **HuggingFace `Osama-Ansar/pakistani-fashion-catalogue`** | `75` real product records across `5` Pakistani retailers (`Breakout`, `Charcoal`, `Cougar`, `Engine`, `Outfitters`) with PKR prices, colors, sizes, and product URLs | https://huggingface.co/datasets/Osama-Ansar/pakistani-fashion-catalogue | `2026-11-27` | Public HuggingFace dataset (`license: other`); fetched live via `backend/load_hf_catalog.py` without authentication and retained with full URL & attribution (`record_type = "reference"`). |

---

## 2. Dataset Separation (`record_type`)

### A. Product Catalogue (`data/products.csv`)
- **`record_type = "reference"` (75 rows):** Fetched directly from `Osama-Ansar/pakistani-fashion-catalogue` via [`backend/load_hf_catalog.py`](backend/load_hf_catalog.py). To refresh the live snapshot:
  ```powershell
  python -m backend.load_hf_catalog
  ```
- **`record_type = "simulated"` (16 rows):** Lahore D2C women's lawn suit SKUs (**ZariLoom Lahore**) spanning `Eid Collection`, `11.11`, `12.12`, and `Summer Lawn`. If HuggingFace is ever unreachable offline during regeneration, fallback catalog rows remain marked `simulated`.

### B. Social Posts (`data/posts.csv` — 3,200 rows)
- **`record_type = "simulated"`:** Synthetic campaign engagement records across `Instagram`, `TikTok`, `Facebook`, and `YouTube` for `ZariLoom Lahore` plus Pakistani lawn retail benchmark context (`Sapphire`, `Khaadi`, `Gul Ahmed`) covering `Reel`, `Product Photo`, `Influencer Post`, `Styling Video`, `Sale Announcement`, and `Eid Campaign`, with controlled anomalies for detector validation.
- **`record_type = "publisher_synced"` / `"youtube_ingested"`:** Live or dry-run YouTube posts synced from **Project 4 / Phase 1** or **Project 1 / Phase 2**.

### C. Audience Comments (`data/comments.csv` — 12,000+ rows)
- **`record_type = "simulated"`:** Linked trilingual comment corpus in **English**, **Roman Urdu**, and **Urdu (Unicode script)** covering `Price inquiry`, `Fabric quality`, `Sizing`, `Delivery`, `Discounts`, `Availability`, `Purchase interest`, and `Delivery complaint`.
- **`record_type = "youtube_ingested"`:** Comments ingested from **Project 1 / Phase 2 (`youtube-comment-sentiment-analysis`)**.

## 3. Downstream Budget Export (`exports/ad_budget_campaigns.csv`)
- Projects campaign telemetry into the strict 12-column schema consumed by **Project 2 / Phase 4 (`digital-advertising-budget-optimizer`)**:
  `date,campaign,platform,impressions,clicks,spend,conversions,revenue,age,gender,city,device`.

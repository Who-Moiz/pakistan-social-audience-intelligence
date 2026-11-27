# Pakistan Social Audience & Campaign Intelligence Engine

> **Ecosystem Role:** **Project 3 / Phase 3** — *Analyze Audience, Clusters & Anomalies* in the 4-Phase Pakistani D2C Marketing Big Data Ecosystem (`Project 4 / Phase 1 Publisher` → `Project 1 / Phase 2 Sentiment` → `Project 3 / Phase 3 Audience Intelligence` → `Project 2 / Phase 4 Budget Optimizer`).

A full-stack FastAPI + React + scikit-learn analytics and marketing Q&A platform anchored on a **Lahore-based Pakistani online fashion brand selling women's lawn suits** (`Eid Collection`, `11.11 Sale`, `12.12 Sale`, `Summer Lawn`) with public benchmark context referencing **Sapphire**, **Khaadi**, and **Gul Ahmed**.

## Features & Spec Coverage

- **Data Scale & Schemas (`data/` + SQLite):**
  - `products.csv`: Pakistani lawn suit SKUs in PKR modeled on `Osama-Ansar/pakistani-fashion-catalogue`.
  - `posts.csv`: **3,200 rows** across `Instagram`, `TikTok`, `Facebook`, `YouTube` and 6 content formats (`Reel`, `Product Photo`, `Influencer Post`, `Styling Video`, `Sale Announcement`, `Eid Campaign`) with full provenance columns.
  - `comments.csv`: **12,000 linked comments** in **English**, **Roman Urdu**, and **Urdu** with `topic`, `sentiment`, and `purchase_intent`.
- **ML Pipeline:**
  - **TF-IDF + K-Means** audience clustering (`Silhouette` & `Davies-Bouldin` scores + 2D SVD projection).
  - **Isolation Forest + MAD Z-score** anomaly detection with peer median comparison & comment drill-down.
- **5-Question Interactive React Dashboard + Marketing Q&A (`http://localhost:3003`):**
  1. *Which content attracts attention?*
  2. *What does the audience want?*
  3. *Which marketing patterns are unusual?*
  4. *Which audience needs should the brand address?*
  5. *What should the marketing team do next?*
  - Plus **Zero-key Deterministic SQL + ML Q&A**, **Data Provenance**, and **One-click Phase 4 Export** (`ad_budget_campaigns.csv` + `ecosystem_signals.json`).

## Setup & Local Run

### 1. Backend (Port `8003`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8003
```

### 2. Frontend (Port `3003`)

```powershell
cd frontend
npm install
npm run dev
```

### 3. Run Tests

```powershell
python -m pytest -q
```

See [PROVENANCE.md](PROVENANCE.md) for full separation between reference and simulated records.

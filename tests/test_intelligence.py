import json
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

import backend.app as app_mod
import backend.db as db_mod
from backend.exporter import AD_BUDGET_COLUMNS, export_for_budget_optimizer
from backend.generate_data import generate_all
from backend.ml_pipeline import run_anomaly_detection, run_audience_clustering
from backend.qa_engine import answer_marketing_question


def test_dataset_generation_and_db_pipeline(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    db_file = data_dir / "test_audience.db"
    monkeypatch.setattr(db_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(db_mod, "DEFAULT_DB_PATH", db_file)

    stats = generate_all(output_dir=data_dir, n_posts=2600, n_comments=10200)
    assert 2500 <= stats["posts"] <= 4000
    assert stats["comments"] >= 10000
    assert stats["products"] >= 20

    posts = pd.read_csv(data_dir / "posts.csv")
    comments = pd.read_csv(data_dir / "comments.csv")
    assert {
        "post_id",
        "brand",
        "platform",
        "campaign",
        "content_type",
        "product_category",
        "likes",
        "comments_count",
        "shares",
        "views",
        "days_since_post",
        "record_type",
    }.issubset(posts.columns)
    assert {
        "post_id",
        "comment_text",
        "language_type",
        "topic",
        "sentiment",
        "purchase_intent",
        "record_type",
    }.issubset(comments.columns)
    assert set(comments["language_type"]) == {"English", "Roman Urdu", "Urdu"}

    db_mod.init_db(db_file)
    clust = run_audience_clustering(db_path=db_file)
    assert clust["metrics"]["n_clusters"] == 5
    assert -1.0 <= clust["metrics"]["silhouette_score"] <= 1.0
    assert len(clust["segments"]) == 5

    anom = run_anomaly_detection(db_path=db_file)
    assert anom["summary"]["flagged_anomalies"] >= 10

    qa = answer_marketing_question("Which content attracts attention?", db_path=db_file)
    assert "avg_views" in str(qa["supporting_rows"])

    exp = export_for_budget_optimizer(db_path=db_file, export_dir=tmp_path / "exports")
    exported_df = pd.read_csv(exp["csv_path"])
    assert list(exported_df.columns) == AD_BUDGET_COLUMNS
    assert set(exported_df["platform"]) == {"Facebook", "Instagram", "Google", "TikTok", "YouTube"}
    assert (exported_df["clicks"] <= exported_df["impressions"]).all()
    assert (exported_df["conversions"] <= exported_df["clicks"]).all()

    # Cross-validate exported CSV directly with Project 2 strict validator if available.
    opt_src = Path(__file__).resolve().parents[2] / "Digital Advertising Budget Optimizer" / "src"
    if opt_src.exists():
        sys.path.insert(0, str(opt_src))
        from ad_budget.schema import validate

        validate(exported_df)

    signals = json.loads(Path(exp["signals_path"]).read_text(encoding="utf-8"))
    assert len(signals["platform_signals"]) == 5


def test_fastapi_endpoints(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    db_file = data_dir / "api_test.db"
    monkeypatch.setattr(db_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(db_mod, "DEFAULT_DB_PATH", db_file)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    db_mod.init_db(db_file)
    app_mod._invalidate_cache()

    client = TestClient(app_mod.app)
    assert client.get("/health").status_code == 200
    assert len(client.get("/api/content-performance").json()["by_content_type"]) == 6
    wants = client.get("/api/audience-wants").json()
    assert len(wants["topics"]) == 8
    assert len(wants["languages"]) == 3
    assert len(client.get("/api/action-plan").json()["actions"]) == 4
    assert client.post("/api/qa", json={"question": "What does the audience want in Roman Urdu?"}).status_code == 200
    assert client.post(
        "/api/ingest/youtube-sentiment",
        json={
            "video_id": "PKLAWN00001",
            "campaign": "Eid Collection",
            "comments": [
                {"comment": "Price please? Need for Eid!", "sentiment": "Positive"},
                {"comment": "Delivery kitne din mein hogi?", "sentiment": "Neutral"},
            ],
        },
    ).status_code == 200

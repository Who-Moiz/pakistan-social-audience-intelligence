import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  Download,
  MessageSquare,
  RefreshCw,
  Send,
  Sparkles,
  Users,
} from "lucide-react";

const API_BASE = "";

type TabId = "q1" | "q2" | "q3" | "q4" | "q5" | "qa" | "provenance";

const CLUSTER_COLORS = ["#0f766e", "#2563eb", "#d97706", "#dc2626", "#7c3aed"];

export default function App() {
  const [tab, setTab] = useState<TabId>("q1");
  const [overview, setOverview] = useState<any>(null);
  const [contentData, setContentData] = useState<any>(null);
  const [platformFilter, setPlatformFilter] = useState("All");
  const [campaignFilter, setCampaignFilter] = useState("All");

  const [wantsData, setWantsData] = useState<any>(null);
  const [langFilter, setLangFilter] = useState("All");
  const [topicFilter, setTopicFilter] = useState("All");
  const [commentSearch, setCommentSearch] = useState("");

  const [anomaliesData, setAnomaliesData] = useState<any>(null);
  const [selectedAnomaly, setSelectedAnomaly] = useState<any>(null);
  const [anomalyComments, setAnomalyComments] = useState<any[]>([]);

  const [clustersData, setClustersData] = useState<any>(null);
  const [actionsData, setActionsData] = useState<any>(null);
  const [provenanceData, setProvenanceData] = useState<any>(null);

  const [qaInput, setQaInput] = useState("");
  const [qaHistory, setQaHistory] = useState<any[]>([]);
  const [statusBanner, setStatusBanner] = useState<string>("");
  const [busy, setBusy] = useState(false);

  const refreshAll = async () => {
    const [ov, act, prov] = await Promise.all([
      fetch(`${API_BASE}/api/overview`).then((r) => r.json()),
      fetch(`${API_BASE}/api/action-plan`).then((r) => r.json()),
      fetch(`${API_BASE}/api/provenance`).then((r) => r.json()),
    ]);
    setOverview(ov);
    setActionsData(act);
    setProvenanceData(prov);
  };

  useEffect(() => {
    refreshAll().catch((err) => setStatusBanner(`API offline: ${err.message}`));
  }, []);

  useEffect(() => {
    const params = new URLSearchParams();
    if (platformFilter !== "All") params.set("platform", platformFilter);
    if (campaignFilter !== "All") params.set("campaign", campaignFilter);
    fetch(`${API_BASE}/api/content-performance?${params.toString()}`)
      .then((r) => r.json())
      .then(setContentData)
      .catch(() => {});
  }, [platformFilter, campaignFilter]);

  useEffect(() => {
    const params = new URLSearchParams();
    if (langFilter !== "All") params.set("language", langFilter);
    if (topicFilter !== "All") params.set("topic", topicFilter);
    if (commentSearch.trim()) params.set("search", commentSearch.trim());
    fetch(`${API_BASE}/api/audience-wants?${params.toString()}`)
      .then((r) => r.json())
      .then(setWantsData)
      .catch(() => {});
  }, [langFilter, topicFilter, commentSearch]);

  useEffect(() => {
    if (tab === "q3" && !anomaliesData) {
      fetch(`${API_BASE}/api/anomalies`)
        .then((r) => r.json())
        .then(setAnomaliesData);
    }
    if (tab === "q4" && !clustersData) {
      fetch(`${API_BASE}/api/clusters`)
        .then((r) => r.json())
        .then(setClustersData);
    }
  }, [tab, anomaliesData, clustersData]);

  const inspectAnomaly = async (row: any) => {
    setSelectedAnomaly(row);
    const res = await fetch(`${API_BASE}/api/anomalies/${row.post_id}/comments`).then((r) =>
      r.json()
    );
    setAnomalyComments(res.comments || []);
  };

  const askQuestion = async (text?: string) => {
    const query = (text ?? qaInput).trim();
    if (!query) return;
    setBusy(true);
    try {
      const res = await fetch(`${API_BASE}/api/qa`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: query }),
      }).then((r) => r.json());
      setQaHistory((prev) => [{ question: query, ...res }, ...prev]);
      if (!text) setQaInput("");
    } finally {
      setBusy(false);
    }
  };

  const triggerIngestSentiment = async () => {
    setBusy(true);
    try {
      const res = await fetch(`${API_BASE}/api/ingest/youtube-sentiment`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video_id: "RE3_PGwDwhw", campaign: "Eid Collection" }),
      });
      const data = await res.json();
      setStatusBanner(
        res.ok
          ? `Ingested ${data.ingested_comments} YouTube comments (${data.post_id}) from Project 1 / Phase 2.`
          : data.detail || "Sentiment ingestion failed."
      );
      setAnomaliesData(null);
      setClustersData(null);
      await refreshAll();
    } finally {
      setBusy(false);
    }
  };

  const triggerSyncPublisher = async () => {
    setBusy(true);
    try {
      const res = await fetch(`${API_BASE}/api/ingest/publisher-videos`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await res.json();
      setStatusBanner(
        res.ok
          ? `Synced ${data.synced_posts} published YouTube videos from Project 4 / Phase 1.`
          : data.detail || "Publisher offline."
      );
      await refreshAll();
    } finally {
      setBusy(false);
    }
  };

  const triggerExportOptimizer = async () => {
    setBusy(true);
    try {
      const res = await fetch(`${API_BASE}/api/export/ad-budget`, { method: "POST" });
      const data = await res.json();
      setStatusBanner(
        `Exported ${data.rows_exported} validated 12-col rows (${data.platforms.join(
          ", "
        )}) & ecosystem_signals.json for Project 2 / Phase 4.`
      );
    } finally {
      setBusy(false);
    }
  };

  const maxViews = Math.max(
    1,
    ...(contentData?.by_content_type || []).map((r: any) => Number(r.avg_views || 0))
  );
  const maxTopicCount = Math.max(
    1,
    ...(wantsData?.topics || []).map((t: any) => Number(t.count || 0))
  );

  return (
    <div className="container">
      <div className="header">
        <div className="badge-row">
          <span className="badge">Project 3 / Phase 3</span>
          <span className="badge">Pakistani D2C Lawn Fashion · ZariLoom Lahore</span>
          <span className="badge">Port 8003 / 3003</span>
        </div>
        <h1 style={{ margin: "4px 0 6px", fontSize: 24 }}>
          Pakistan Social Audience &amp; Campaign Intelligence Engine
        </h1>
        <p style={{ margin: 0, opacity: 0.9, fontSize: 14 }}>
          Posts, trilingual comments (English / Roman Urdu / Urdu), TF-IDF K-Means segmentation,
          Isolation Forest anomaly detection, interactive Marketing Q&amp;A, and Phase 4 Budget export.
        </p>
      </div>

      {statusBanner && (
        <div
          className="card"
          style={{
            marginBottom: 14,
            background: "#ecfeff",
            borderColor: "#06b6d4",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
          }}
        >
          <span style={{ fontSize: 13, fontWeight: 600 }}>{statusBanner}</span>
          <button className="btn secondary" onClick={() => setStatusBanner("")}>
            Dismiss
          </button>
        </div>
      )}

      <div className="kpi-grid">
        <div className="card">
          <div style={{ fontSize: 12, color: "#64748b" }}>Lawn Suit SKUs</div>
          <div style={{ fontSize: 24, fontWeight: 700 }}>
            {overview?.counts?.products ?? "—"}
          </div>
          <div style={{ fontSize: 12, color: "#0f766e" }}>ZariLoom + Retail Benchmarks</div>
        </div>
        <div className="card">
          <div style={{ fontSize: 12, color: "#64748b" }}>Social Posts Analyzed</div>
          <div style={{ fontSize: 24, fontWeight: 700 }}>
            {overview?.counts?.posts?.toLocaleString() ?? "—"}
          </div>
          <div style={{ fontSize: 12, color: "#64748b" }}>Instagram · TikTok · Facebook · YouTube</div>
        </div>
        <div className="card">
          <div style={{ fontSize: 12, color: "#64748b" }}>Linked Comments</div>
          <div style={{ fontSize: 24, fontWeight: 700 }}>
            {overview?.counts?.comments?.toLocaleString() ?? "—"}
          </div>
          <div style={{ fontSize: 12, color: "#64748b" }}>English · Roman Urdu · Urdu</div>
        </div>
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ fontSize: 12, color: "#64748b", fontWeight: 600 }}>Ecosystem Sync</div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            <button className="btn secondary" onClick={triggerSyncPublisher} disabled={busy}>
              <RefreshCw size={12} /> Phase 1 Videos
            </button>
            <button className="btn secondary" onClick={triggerIngestSentiment} disabled={busy}>
              <RefreshCw size={12} /> Phase 2 Sentiment
            </button>
            <button className="btn" onClick={triggerExportOptimizer} disabled={busy}>
              <Download size={12} /> Export to Phase 4
            </button>
          </div>
        </div>
      </div>

      <div className="tabs">
        <button className={`tab-btn ${tab === "q1" ? "active" : ""}`} onClick={() => setTab("q1")}>
          <BarChart3 size={15} /> Q1. Content Attention
        </button>
        <button className={`tab-btn ${tab === "q2" ? "active" : ""}`} onClick={() => setTab("q2")}>
          <MessageSquare size={15} /> Q2. Audience Wants
        </button>
        <button className={`tab-btn ${tab === "q3" ? "active" : ""}`} onClick={() => setTab("q3")}>
          <AlertTriangle size={15} /> Q3. Unusual Patterns
        </button>
        <button className={`tab-btn ${tab === "q4" ? "active" : ""}`} onClick={() => setTab("q4")}>
          <Users size={15} /> Q4. Audience Segments
        </button>
        <button className={`tab-btn ${tab === "q5" ? "active" : ""}`} onClick={() => setTab("q5")}>
          <CheckCircle2 size={15} /> Q5. Next Actions
        </button>
        <button className={`tab-btn ${tab === "qa" ? "active" : ""}`} onClick={() => setTab("qa")}>
          <Sparkles size={15} /> Marketing Q&amp;A
        </button>
        <button
          className={`tab-btn ${tab === "provenance" ? "active" : ""}`}
          onClick={() => setTab("provenance")}
        >
          <Database size={15} /> Data Provenance
        </button>
      </div>

      {tab === "q1" && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
            <div>
              <h2 style={{ margin: 0, fontSize: 18 }}>1. Which content attracts attention?</h2>
              <p style={{ margin: "4px 0 14px", color: "#475569", fontSize: 13 }}>
                Compares Reels, Product Photos, Influencer Posts, Styling Videos, Sale Announcements,
                and Eid Campaigns across lawn campaigns.
              </p>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <select value={platformFilter} onChange={(e) => setPlatformFilter(e.target.value)}>
                <option value="All">All Platforms</option>
                <option value="Instagram">Instagram</option>
                <option value="TikTok">TikTok</option>
                <option value="Facebook">Facebook</option>
                <option value="YouTube">YouTube</option>
              </select>
              <select value={campaignFilter} onChange={(e) => setCampaignFilter(e.target.value)}>
                <option value="All">All Campaigns</option>
                <option value="Eid Collection">Eid Collection</option>
                <option value="11.11">11.11</option>
                <option value="12.12">12.12</option>
                <option value="Summer Lawn">Summer Lawn</option>
              </select>
            </div>
          </div>

          <div className="grid-2">
            <div>
              <h3 style={{ fontSize: 14, marginBottom: 10 }}>Average Views by Content Type</h3>
              {(contentData?.by_content_type || []).map((row: any) => (
                <div className="bar-row" key={row.content_type}>
                  <strong>{row.content_type}</strong>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{ width: `${Math.round((row.avg_views / maxViews) * 100)}%` }}
                    />
                  </div>
                  <span>{Number(row.avg_views).toLocaleString()}</span>
                </div>
              ))}
            </div>
            <div>
              <h3 style={{ fontSize: 14, marginBottom: 10 }}>Format Performance Table</h3>
              <table>
                <thead>
                  <tr>
                    <th>Format</th>
                    <th>Posts</th>
                    <th>Avg Views</th>
                    <th>Avg Shares</th>
                    <th>Eng %</th>
                  </tr>
                </thead>
                <tbody>
                  {(contentData?.by_content_type || []).map((r: any) => (
                    <tr key={r.content_type}>
                      <td>{r.content_type}</td>
                      <td>{r.posts}</td>
                      <td>{Number(r.avg_views).toLocaleString()}</td>
                      <td>{r.avg_shares}</td>
                      <td>{r.avg_engagement_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {tab === "q2" && (
        <div className="card">
          <h2 style={{ margin: 0, fontSize: 18 }}>2. What does the audience want?</h2>
          <p style={{ margin: "4px 0 14px", color: "#475569", fontSize: 13 }}>
            Topic demand, English vs Roman Urdu vs Urdu language split, purchase intent funnel,
            and live bilingual comment explorer.
          </p>

          <div className="grid-2" style={{ marginBottom: 16 }}>
            <div>
              <h3 style={{ fontSize: 14 }}>Topic Demand Breakdown</h3>
              {(wantsData?.topics || []).map((t: any) => (
                <div className="bar-row" key={t.topic}>
                  <span>{t.topic}</span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{ width: `${Math.round((t.count / maxTopicCount) * 100)}%` }}
                    />
                  </div>
                  <span>
                    {t.count} ({t.share_pct}%)
                  </span>
                </div>
              ))}
            </div>
            <div>
              <h3 style={{ fontSize: 14 }}>Languages &amp; Purchase Intent</h3>
              <table style={{ marginBottom: 12 }}>
                <thead>
                  <tr>
                    <th>Language</th>
                    <th>Comments</th>
                    <th>Share</th>
                  </tr>
                </thead>
                <tbody>
                  {(wantsData?.languages || []).map((l: any) => (
                    <tr key={l.language_type}>
                      <td>{l.language_type}</td>
                      <td>{l.count}</td>
                      <td>{l.share_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <table>
                <thead>
                  <tr>
                    <th>Purchase Intent</th>
                    <th>Comments</th>
                    <th>Share</th>
                  </tr>
                </thead>
                <tbody>
                  {(wantsData?.purchase_intents || []).map((i: any) => (
                    <tr key={i.purchase_intent}>
                      <td>{i.purchase_intent}</td>
                      <td>{i.count}</td>
                      <td>{i.share_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
            <select value={langFilter} onChange={(e) => setLangFilter(e.target.value)}>
              <option value="All">All Languages</option>
              <option value="English">English</option>
              <option value="Roman Urdu">Roman Urdu</option>
              <option value="Urdu">Urdu</option>
            </select>
            <select value={topicFilter} onChange={(e) => setTopicFilter(e.target.value)}>
              <option value="All">All Topics</option>
              {(wantsData?.topics || []).map((t: any) => (
                <option value={t.topic} key={t.topic}>
                  {t.topic}
                </option>
              ))}
            </select>
            <input
              className="input"
              placeholder="Search comments (e.g. Karachi, discount, courier)..."
              value={commentSearch}
              onChange={(e) => setCommentSearch(e.target.value)}
              style={{ minWidth: 260 }}
            />
          </div>

          <table>
            <thead>
              <tr>
                <th>Comment</th>
                <th>Language</th>
                <th>Topic</th>
                <th>Sentiment</th>
                <th>Intent</th>
                <th>Campaign</th>
              </tr>
            </thead>
            <tbody>
              {(wantsData?.sample_comments || []).slice(0, 20).map((c: any, idx: number) => (
                <tr key={`${c.post_id}-${idx}`}>
                  <td dir="auto">{c.comment_text}</td>
                  <td>{c.language_type}</td>
                  <td>{c.topic}</td>
                  <td>
                    <span
                      className={`pill ${
                        c.sentiment === "Positive"
                          ? "pill-pos"
                          : c.sentiment === "Negative"
                          ? "pill-neg"
                          : "pill-neu"
                      }`}
                    >
                      {c.sentiment}
                    </span>
                  </td>
                  <td>{c.purchase_intent}</td>
                  <td>{c.campaign}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "q3" && (
        <div className="card">
          <h2 style={{ margin: 0, fontSize: 18 }}>3. Which marketing patterns are unusual?</h2>
          <p style={{ margin: "4px 0 14px", color: "#475569", fontSize: 13 }}>
            Isolation Forest + peer-group median comparison flags viral breakouts, engagement drops,
            and delivery complaint storms. Click any row to inspect linked comments.
          </p>

          <div className="grid-2">
            <div>
              <table>
                <thead>
                  <tr>
                    <th>Post</th>
                    <th>Platform / Format</th>
                    <th>Anomaly Type</th>
                    <th>Views vs Peer</th>
                    <th>Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {(anomaliesData?.anomalies || []).map((a: any) => (
                    <tr
                      key={a.post_id}
                      onClick={() => inspectAnomaly(a)}
                      style={{
                        cursor: "pointer",
                        background:
                          selectedAnomaly?.post_id === a.post_id ? "#f0fdfa" : "transparent",
                      }}
                    >
                      <td>
                        <strong>{a.post_id}</strong>
                        <div style={{ fontSize: 11, color: "#64748b" }}>{a.campaign}</div>
                      </td>
                      <td>
                        {a.platform} · {a.content_type}
                      </td>
                      <td>
                        <span className="pill pill-warn">{a.anomaly_type}</span>
                      </td>
                      <td>
                        {a.views.toLocaleString()} / {a.peer_median_views.toLocaleString()}
                      </td>
                      <td>{a.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="card" style={{ background: "#f8fafc" }}>
              <h3 style={{ marginTop: 0, fontSize: 15 }}>Anomaly Drill-Down</h3>
              {!selectedAnomaly ? (
                <p style={{ color: "#64748b", fontSize: 13 }}>
                  Select any flagged post on the left to view peer metrics and root-cause comments.
                </p>
              ) : (
                <>
                  <p style={{ fontSize: 13 }}>
                    <strong>{selectedAnomaly.post_id}</strong> ({selectedAnomaly.brand} ·{" "}
                    {selectedAnomaly.platform}) — {selectedAnomaly.anomaly_type}
                  </p>
                  <p style={{ fontSize: 12, color: "#475569" }}>
                    Engagement: <strong>{selectedAnomaly.engagement_rate_pct}%</strong> vs Peer{" "}
                    <strong>{selectedAnomaly.peer_median_eng_pct}%</strong> | Negative share:{" "}
                    <strong>{selectedAnomaly.negative_share_pct}%</strong> | Delivery complaints:{" "}
                    <strong>{selectedAnomaly.complaint_share_pct}%</strong>
                  </p>
                  <ul style={{ paddingLeft: 18, fontSize: 13 }}>
                    {anomalyComments.map((cm, i) => (
                      <li key={i} style={{ marginBottom: 6 }}>
                        <span>{cm.comment_text}</span>{" "}
                        <span className="pill pill-neu">{cm.topic}</span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {tab === "q4" && (
        <div className="card">
          <h2 style={{ margin: 0, fontSize: 18 }}>
            4. Which audience needs should the brand address?
          </h2>
          <p style={{ margin: "4px 0 14px", color: "#475569", fontSize: 13 }}>
            TF-IDF + K-Means segmentation (Silhouette:{" "}
            <strong>{clustersData?.metrics?.silhouette_score ?? "—"}</strong> · Davies-Bouldin:{" "}
            <strong>{clustersData?.metrics?.davies_bouldin_index ?? "—"}</strong>)
          </p>

          <div className="grid-2" style={{ marginBottom: 16 }}>
            <div className="card" style={{ background: "#f8fafc" }}>
              <h3 style={{ marginTop: 0, fontSize: 14 }}>2D TruncatedSVD Cluster Projection</h3>
              <svg viewBox="0 0 420 260" style={{ width: "100%", height: 240, background: "#fff", borderRadius: 8 }}>
                {(clustersData?.scatter_points || []).map((pt: any, i: number) => {
                  const cx = 210 + Number(pt.x) * 140;
                  const cy = 130 - Number(pt.y) * 120;
                  return (
                    <circle
                      key={i}
                      cx={Math.max(10, Math.min(410, cx))}
                      cy={Math.max(10, Math.min(250, cy))}
                      r={3.2}
                      fill={CLUSTER_COLORS[pt.cluster_id % CLUSTER_COLORS.length]}
                      fillOpacity={0.72}
                    >
                      <title>{`${pt.segment_name}: ${pt.comment_text}`}</title>
                    </circle>
                  );
                })}
              </svg>
            </div>

            <div style={{ display: "grid", gap: 10 }}>
              {(clustersData?.segments || []).map((s: any, idx: number) => (
                <div
                  key={s.cluster_id}
                  className="card"
                  style={{
                    borderLeft: `4px solid ${CLUSTER_COLORS[s.cluster_id % CLUSTER_COLORS.length]}`,
                    padding: 12,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700, fontSize: 14 }}>
                    <span>
                      {idx + 1}. {s.segment_name}
                    </span>
                    <span>
                      {s.comment_count.toLocaleString()} ({s.share_pct}%)
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: "#475569", margin: "4px 0" }}>
                    {s.need_summary}
                  </div>
                  <div style={{ fontSize: 12, color: "#0f766e", fontWeight: 600 }}>
                    Action: {s.recommended_action}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {tab === "q5" && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap" }}>
            <div>
              <h2 style={{ margin: 0, fontSize: 18 }}>
                5. What should the marketing team do next?
              </h2>
              <p style={{ margin: "4px 0 14px", color: "#475569", fontSize: 13 }}>
                Evidence-backed plan connecting audience insights directly to Phase 4 PKR budget
                reallocation.
              </p>
            </div>
            <button className="btn" onClick={triggerExportOptimizer} disabled={busy}>
              <Download size={14} /> Export CSV &amp; Signals for Phase 4
            </button>
          </div>
          <div className="grid-2">
            {(actionsData?.actions || []).map((act: any) => (
              <div className="card" key={act.pillar}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <strong>{act.pillar}</strong>
                  <span className="pill pill-warn">{act.priority} Priority</span>
                </div>
                <p style={{ fontSize: 13, color: "#475569", margin: "4px 0" }}>
                  <strong>Evidence:</strong> {act.evidence}
                </p>
                <p style={{ fontSize: 13, color: "#0f172a", margin: "6px 0 0" }}>
                  <strong>Next Step:</strong> {act.recommendation}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "qa" && (
        <div className="card">
          <h2 style={{ margin: 0, fontSize: 18 }}>Interactive Marketing Q&amp;A Engine</h2>
          <p style={{ margin: "4px 0 12px", color: "#475569", fontSize: 13 }}>
            Zero-key deterministic SQL + ML query engine over SQLite tables (optional LLM hybrid
            supported via <code>.env</code>).
          </p>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 }}>
            {[
              "Which content attracts attention?",
              "What does the audience want in Roman Urdu?",
              "Which marketing patterns are unusual?",
              "Which audience clusters should we address?",
              "What should the marketing team do next?",
              "Compare Sapphire, Khaadi, and Gul Ahmed lawn catalog prices",
            ].map((q) => (
              <button key={q} className="btn secondary" onClick={() => askQuestion(q)} disabled={busy}>
                {q}
              </button>
            ))}
          </div>

          <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
            <input
              className="input"
              style={{ flex: 1 }}
              placeholder="Ask a marketing question about Pakistani lawn campaigns..."
              value={qaInput}
              onChange={(e) => setQaInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && askQuestion()}
            />
            <button className="btn" onClick={() => askQuestion()} disabled={busy}>
              <Send size={14} /> Ask
            </button>
          </div>

          {qaHistory.map((item, idx) => (
            <div className="card" key={idx} style={{ marginBottom: 12, background: "#f8fafc" }}>
              <div style={{ fontWeight: 700, marginBottom: 6 }}>Q: {item.question}</div>
              <div style={{ fontSize: 14, marginBottom: 10 }}>{item.answer}</div>
              {item.supporting_rows?.length > 0 && (
                <table style={{ marginBottom: 8, background: "#fff" }}>
                  <thead>
                    <tr>
                      {Object.keys(item.supporting_rows[0]).map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {item.supporting_rows.slice(0, 6).map((r: any, ri: number) => (
                      <tr key={ri}>
                        {Object.values(r).map((val: any, ci: number) => (
                          <td key={ci}>{String(val ?? "")}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              <div style={{ fontSize: 11, color: "#64748b" }}>
                <strong>Source:</strong> <code>{item.sql_used}</code>
              </div>
            </div>
          ))}
        </div>
      )}

      {tab === "provenance" && (
        <div className="card">
          <h2 style={{ margin: 0, fontSize: 18 }}>Data Provenance &amp; Academic / Open References</h2>
          <p style={{ margin: "4px 0 14px", color: "#475569", fontSize: 13 }}>
            Strict separation between open reference records (<code>record_type = reference</code>)
            and simulated/ingested engagement logs (<code>simulated</code>,{" "}
            <code>youtube_ingested</code>, <code>publisher_synced</code>), with full source URLs,
            collection dates, and reuse-permission notes.
          </p>

          <h3 style={{ fontSize: 14 }}>External Academic &amp; Open Data References</h3>
          <table style={{ marginBottom: 18 }}>
            <thead>
              <tr>
                <th>Reference</th>
                <th>Scope &amp; Context</th>
                <th>URL</th>
                <th>Date</th>
                <th>Reuse Permission</th>
              </tr>
            </thead>
            <tbody>
              {(provenanceData?.external_references || []).map((ref: any, idx: number) => (
                <tr key={idx}>
                  <td><strong>{ref.name}</strong></td>
                  <td>{ref.scope}</td>
                  <td>
                    <a href={ref.url} target="_blank" rel="noreferrer" style={{ color: "#0f766e" }}>
                      {ref.url}
                    </a>
                  </td>
                  <td>{ref.collection_date}</td>
                  <td>{ref.reuse_permission}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <div className="grid-2" style={{ marginBottom: 16 }}>
            <div>
              <h3 style={{ fontSize: 14 }}>Products Provenance</h3>
              <table>
                <thead>
                  <tr>
                    <th>Record Type</th>
                    <th>Source</th>
                    <th>Reuse Permission</th>
                    <th>Rows</th>
                  </tr>
                </thead>
                <tbody>
                  {(provenanceData?.products_provenance || []).map((p: any, i: number) => (
                    <tr key={i}>
                      <td>
                        <span className={`pill ${p.record_type === "reference" ? "pill-pos" : "pill-neu"}`}>
                          {p.record_type}
                        </span>
                      </td>
                      <td>{p.data_source}</td>
                      <td>{p.reuse_permission}</td>
                      <td>{p.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div>
              <h3 style={{ fontSize: 14 }}>Posts &amp; Comments Provenance</h3>
              <table>
                <thead>
                  <tr>
                    <th>Table / Type</th>
                    <th>Source</th>
                    <th>Date</th>
                    <th>Rows</th>
                  </tr>
                </thead>
                <tbody>
                  {(provenanceData?.posts_provenance || []).map((p: any, i: number) => (
                    <tr key={`post-${i}`}>
                      <td><span className="pill pill-neu">posts · {p.record_type}</span></td>
                      <td>{p.data_source}</td>
                      <td>{p.collection_date}</td>
                      <td>{p.count}</td>
                    </tr>
                  ))}
                  {(provenanceData?.comments_provenance || []).map((c: any, i: number) => (
                    <tr key={`cmt-${i}`}>
                      <td><span className="pill pill-neu">comments · {c.record_type}</span></td>
                      <td>{c.data_source}</td>
                      <td>{c.collection_date}</td>
                      <td>{c.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <h3 style={{ fontSize: 14 }}>Product Catalogue Sample (Reference HF + Simulated Lawn SKUs)</h3>
          <table>
            <thead>
              <tr>
                <th>SKU / ID</th>
                <th>Title</th>
                <th>Brand</th>
                <th>Category</th>
                <th>Price (PKR)</th>
                <th>Record Type</th>
                <th>Data Source</th>
              </tr>
            </thead>
            <tbody>
              {(provenanceData?.products || []).slice(0, 20).map((p: any) => (
                <tr key={p.product_id}>
                  <td>{p.sku_code}</td>
                  <td>{p.title}</td>
                  <td>{p.brand}</td>
                  <td>{p.category} · {p.sub_category}</td>
                  <td>Rs. {Number(p.price_pkr).toLocaleString()}</td>
                  <td>
                    <span className={`pill ${p.record_type === "reference" ? "pill-pos" : "pill-neu"}`}>
                      {p.record_type}
                    </span>
                  </td>
                  <td>{p.data_source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

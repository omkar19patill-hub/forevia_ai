"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { useAuthGuard } from "../lib/useAuthGuard";
import { supabase } from "../lib/supabaseClient";
import { api, FALLBACK_LABEL, SLOW_SERVER_TIMEOUT_MS } from "../lib/api";
import { crowdLevel } from "../lib/crowdLevel";
import ServerWait from "../components/ServerWait";


const NAV_LINKS = [
  { label: "Dashboard", href: "/dashboard", icon: "⬡" },
  { label: "Commuter", href: "/commuter", icon: "🚆" },
  { label: "Analytics", href: "/analytics", icon: "📊" },
  { label: "Alerts", href: "/alerts", icon: "🔔" },
  { label: "Map", href: "/map", icon: "🗺" },
];

// Model alerts are only "very_high" or "high" (crowdLevel). "moderate" and "info" come only from user reports.
type Severity = "very_high" | "high" | "moderate" | "info";

interface Alert {
  id: number;
  severity: Severity;
  location: string;
  mode: string;
  title: string;
  desc: string;
  time: string;
  crowd: number;
  active: boolean;
  // "model" = backend prediction, "user" = user report; unset = hardcoded or offline sample.
  source?: "model" | "user";
}

function sourceLabel(a: Alert): string {
  if (a.source === "model") return "PREDICTED";
  if (a.source === "user") return "USER REPORT";
  return "SAMPLE";
}

const SEV_CONFIG: Record<Severity, { color: string; bg: string; border: string; label: string; icon: string }> = {
  very_high: { color: "#EF4444", bg: "rgba(239,68,68,0.08)", border: "#7f1d1d", label: "VERY HIGH", icon: "🚨" },
  high:     { color: "#F97316", bg: "rgba(249,115,22,0.07)", border: "#78350f", label: "HIGH",     icon: "⚠️" },
  moderate: { color: "#FDE047", bg: "rgba(253,224,71,0.06)", border: "#78350f", label: "MODERATE", icon: "🔶" },
  info:     { color: "#60A5FA", bg: "rgba(96,165,250,0.06)", border: "#1e3a5f", label: "INFO",     icon: "ℹ️" },
};

// Moderate/info user reports appear only under "all".
const FILTER_OPTIONS: (Severity | "all")[] = ["all", "very_high", "high"];

export default function AlertsPage() {
  const { userName, isLoading: authLoading, logout } = useAuthGuard();
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [filter, setFilter] = useState<Severity | "all">("all");
  const [time, setTime] = useState("");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [userReport, setUserReport] = useState("");
  const [submitted, setSubmitted] = useState(false);
  const [reportSaved, setReportSaved] = useState(false);
  const [reportFallback, setReportFallback] = useState(false);
  // Number of locations /compare returned (null until the first fetch); sample when the fallback was used.
  const [zoneCount, setZoneCount] = useState<number | null>(null);
  const [zonesSample, setZonesSample] = useState(false);

  useEffect(() => {
    const tick = () => {
      const n = new Date();
      setTime(n.toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }));
    };
    tick();
    const iv = setInterval(tick, 1000);
    return () => clearInterval(iv);
  }, []);

  // Poll the backend's model predictions (/compare) every 10s
  useEffect(() => {
    let inFlight = false; // skip a tick while the previous request is still running (Render cold start)
    const fetchAlerts = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const hour = new Date().getHours();
        const data = await api.getCompare(hour);
        const locations = data.ranked_locations || [];
        
        let idCounter = 1;
        const newAlerts: Alert[] = [];
        
        for (const loc of locations) {
          const score = loc.crowd_score;
          const { level } = crowdLevel(score);
          if (level !== "Very High" && level !== "High") continue; // alerts only at High and above

          const veryHigh = level === "Very High";
          const severity: Severity = veryHigh ? "very_high" : "high";
          const active = true;
          const title = `${veryHigh ? "Very high" : "High"} crowd${data.offline ? "" : " predicted"} — ${loc.location}`;
          const desc = data.offline
            ? "Sample alert shown because the backend is offline. This is not a prediction."
            : veryHigh
            ? `The model predicts ${loc.location} to be near or above capacity this hour. Avoid if you can.`
            : `The model predicts a high crowd at ${loc.location} this hour. Expect it to be crowded.`;

          newAlerts.push({
            id: idCounter++,
            severity,
            location: loc.location,
            mode: ((loc.type || "transit").charAt(0).toUpperCase() + (loc.type || "transit").slice(1)).replace("_", " "),
            title,
            desc,
            time: data.offline ? "Offline sample" : "Model prediction",
            crowd: score,
            active,
            source: data.offline ? undefined : "model",
          });
        }
        
        let userAlerts: Alert[] = [];
        try {
          const { data: dbData } = await supabase
            .from("crowd_alerts")
            .select("*")
            .eq("active", true)
            .order("created_at", { ascending: false })
            .limit(10)
            .abortSignal(AbortSignal.timeout(SLOW_SERVER_TIMEOUT_MS)); // never hang, so inFlight is always released
            
          if (dbData) {
            userAlerts = dbData.map((d: any) => ({
              id: idCounter++,
              // Backend report words: critical -> very_high; high, moderate, info unchanged.
              severity: (d.severity === "critical" ? "very_high" : d.severity) as Severity,
              location: d.location,
              mode: d.mode,
              title: `[USER REPORT] ${d.title}`,
              desc: d.description,
              time: "Just now",
              crowd: d.crowd,
              active: d.active,
              source: "user" as const,
            }));
          }
        } catch (e) {
          console.error("Supabase fetch error", e);
        }
        
        // Always replace: an empty list means nothing qualifies this hour (the page then says so).
        setAlerts([...userAlerts, ...newAlerts]);
        // Set together with the alerts so "No alerts predicted" never flashes while user reports load.
        setZoneCount(locations.length);
        setZonesSample(Boolean(data.offline));
      } catch (err) {
        console.error("Failed to fetch alerts:", err);
      } finally {
        inFlight = false;
      }
    };
    
    fetchAlerts();
    const iv = setInterval(fetchAlerts, 10000);
    return () => clearInterval(iv);
  }, []);

  const filtered = filter === "all" ? alerts : alerts.filter(a => a.severity === filter);
  const activeVeryHigh = alerts.filter(a => a.severity === "very_high" && a.active).length;
  const veryHighIsSample = alerts.some(a => a.severity === "very_high" && a.active && !a.source);

  const handleReport = async () => {
    if (!userReport) return;
    let saved = false;
    let isFallback = true;
    try {
      const aiData = await api.postReportAI(userReport);
      isFallback = aiData?.source !== "llm";
      if (aiData && aiData.status === "success") {
        // The crowd_alerts table is not in supabase_setup.sql, so this normally fails; report it honestly.
        const { error } = await supabase.from("crowd_alerts").insert([
          // The label goes in the title because the table has no source column.
          isFallback ? { ...aiData.data, title: `${aiData.data.title} · ${FALLBACK_LABEL}` } : aiData.data,
        ]);
        saved = !error;
      }
    } catch { /* ignore */ }
    setReportSaved(saved);
    setReportFallback(isFallback);
    setSubmitted(true);
    setTimeout(() => setSubmitted(false), 3000);
    setUserReport("");
  };

  return (
    <div className="bg-pattern-dark" style={{ minHeight: "100vh", fontFamily: "var(--font-body)", color: "#fff", position: "relative" }}>
      <div className="ambient-glow" />
      {authLoading && (
        <div style={{ position: "fixed", inset: 0, background: "#0A0A0A", display: "flex", alignItems: "center", justifyContent: "center", zIndex: 999 }}>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "#444", letterSpacing: "0.1em" }}>AUTHENTICATING...</div>
        </div>
      )}
      {/* NAV */}
      <nav className="glass-dark" style={{ position: "sticky", top: 0, zIndex: 100, height: 72, borderBottom: "1px solid rgba(255,255,255,0.05)", display: "flex", alignItems: "center", padding: "0 clamp(20px,5vw,64px)" }}>
        <Link href="/" style={{ display: "flex", alignItems: "center", gap: 10, textDecoration: "none", flexShrink: 0 }}>
          <div style={{ width: 34, height: 34, background: "var(--color-accent)", display: "flex", alignItems: "center", justifyContent: "center" }}>
            <span style={{ fontFamily: "var(--font-display)", fontSize: 15, color: "#000" }}>FV</span>
          </div>
          <span style={{ fontFamily: "var(--font-display)", fontSize: 20, color: "#fff", letterSpacing: "0.02em" }}>FOREVIA<span style={{ color: "var(--color-accent)" }}> MUMBAI</span></span>
        </Link>
        <div className="hide-mobile" style={{ display: "flex", gap: 4, marginLeft: "auto", marginRight: 24, alignItems: "center" }}>
          {NAV_LINKS.map(n => (
            <Link key={n.label} href={n.href} className="nav-link" style={{ color: n.href === "/alerts" ? "var(--color-accent)" : "#666", padding: "8px 14px", display: "flex", alignItems: "center", gap: 6, fontSize: 12, borderBottom: n.href === "/alerts" ? "2px solid var(--color-accent)" : "2px solid transparent" }}>{n.icon} {n.label}</Link>
          ))}
          <div style={{ width: 1, height: 20, background: "#333", margin: "0 8px" }} />
          <div className="hide-mobile" style={{ display: "flex", alignItems: "center", gap: 8, padding: "4px 12px", background: "rgba(34,197,94,0.08)", border: "1px solid rgba(34,197,94,0.2)" }}>
            <span style={{ width: 6, height: 6, borderRadius: "50%", background: "#22C55E", display: "inline-block", animation: "live-pulse 1.4s ease-in-out infinite" }} />
            <span style={{ fontFamily: "var(--font-condensed)", fontSize: 11, color: "#22C55E", letterSpacing: "0.06em", fontWeight: 700 }}>{userName}</span>
          </div>
        </div>
        <button onClick={logout} className="hide-mobile" style={{ background: "rgba(239,68,68,0.08)", border: "1px solid rgba(239,68,68,0.2)", color: "#EF4444", padding: "8px 16px", fontFamily: "var(--font-condensed)", fontSize: 11, fontWeight: 700, letterSpacing: "0.08em", textTransform: "uppercase", cursor: "pointer" }}
          onMouseEnter={e => (e.currentTarget.style.background = "rgba(239,68,68,0.15)")}
          onMouseLeave={e => (e.currentTarget.style.background = "rgba(239,68,68,0.08)")}>
          Logout
        </button>
        <button className="hide-desktop" onClick={() => setMobileMenuOpen(!mobileMenuOpen)} style={{ marginLeft: "auto", background: "none", border: "none", color: "#fff", fontSize: 24, cursor: "pointer" }}>{mobileMenuOpen ? "×" : "≡"}</button>
      </nav>

      {/* VERY HIGH BANNER */}
      {activeVeryHigh > 0 && (
        <div style={{ background: "rgba(239,68,68,0.12)", borderBottom: "1px solid #7f1d1d", padding: "12px clamp(20px,5vw,64px)", display: "flex", alignItems: "center", gap: 12 }}>
          <span style={{ width: 8, height: 8, borderRadius: "50%", background: "#EF4444", display: "inline-block", animation: "live-pulse 1.4s ease-in-out infinite" }} />
          <span style={{ fontFamily: "var(--font-condensed)", fontSize: 11, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", color: "#EF4444" }}>
            {activeVeryHigh} VERY HIGH ALERT{activeVeryHigh > 1 ? "S" : ""} {veryHighIsSample ? "— SAMPLE DATA" : "PREDICTED FOR THIS HOUR"}
          </span>
          <span style={{ marginLeft: "auto", fontFamily: "var(--font-mono)", fontSize: 10, color: "#666" }}>{time} IST</span>
        </div>
      )}

      {/* HEADER */}
      <div className="glass-dark" style={{ borderBottom: "1px solid rgba(255,255,255,0.05)", padding: "40px clamp(20px,5vw,64px)", position: "relative", overflow: "hidden" }}>
        <div style={{ position: "absolute", top: -100, right: -100, width: 300, height: 300, background: "radial-gradient(circle, rgba(255, 224, 102, 0.1) 0%, transparent 70%)", filter: "blur(40px)", pointerEvents: "none" }} />
        <div style={{ maxWidth: 1400, margin: "0 auto", position: "relative", zIndex: 1 }}>
          <div style={{ fontFamily: "var(--font-condensed)", fontSize: 11, fontWeight: 700, letterSpacing: "0.14em", textTransform: "uppercase", color: "#888", marginBottom: 12 }}>
            Alert Center · {time} IST · Auto-refreshing
          </div>
          <h1 style={{ fontFamily: "var(--font-display)", fontSize: "clamp(36px,5vw,72px)", lineHeight: 0.93, color: "#fff", margin: "0 0 8px" }}>
            CROWD <span style={{ color: "var(--color-accent)" }}>ALERTS</span>
          </h1>
          <p style={{ fontFamily: "var(--font-body)", fontSize: 14, color: "#666", maxWidth: 600 }}>
            Crowd alerts generated from the model&apos;s predictions for the current hour at Mumbai locations — stations, metro, bus stops and other places.
          </p>
        </div>
      </div>

      <div style={{ maxWidth: 1400, margin: "0 auto", padding: "32px clamp(20px,5vw,64px)" }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 340px", gap: 24, alignItems: "start" }}>

          {/* ALERT FEED */}
          <div>
            {/* Summary Stats */}
            <div className="glass-panel" style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 0, marginBottom: 32, overflow: "hidden", border: "1px solid rgba(255,255,255,0.08)" }}>
              {[
                { label: "Very High", count: alerts.filter(a => a.severity === "very_high").length, color: "#EF4444" },
                { label: "High", count: alerts.filter(a => a.severity === "high").length, color: "#F97316" },
              ].map((s, i) => (
                <div key={s.label} style={{ padding: "20px", background: "rgba(0,0,0,0.3)", borderRight: i < 1 ? "1px solid rgba(255,255,255,0.05)" : "none", textAlign: "center" }}>
                  <div style={{ fontFamily: "var(--font-heading)", fontSize: 32, fontWeight: 800, color: s.color, lineHeight: 1 }}>{s.count}</div>
                  <div style={{ fontFamily: "var(--font-condensed)", fontSize: 11, color: "#aaa", letterSpacing: "0.1em", textTransform: "uppercase", marginTop: 6 }}>{s.label}</div>
                </div>
              ))}
            </div>

            {/* Filter Bar */}
            <div style={{ display: "flex", gap: 8, marginBottom: 24, flexWrap: "wrap" }}>
              {FILTER_OPTIONS.map(f => (
                <button key={f} onClick={() => setFilter(f)} style={{
                  padding: "10px 20px",
                  background: filter === f ? (f === "all" ? "var(--color-accent)" : SEV_CONFIG[f as Severity]?.color || "var(--color-accent)") : "rgba(25,25,25,0.4)",
                  border: `1px solid ${filter === f ? "transparent" : "rgba(255,255,255,0.08)"}`,
                  color: filter === f ? "#000" : "#999",
                  borderRadius: 8,
                  backdropFilter: "blur(12px)",
                  fontFamily: "var(--font-condensed)", fontSize: 12, fontWeight: 700, letterSpacing: "0.08em",
                  textTransform: "uppercase", cursor: "pointer", transition: "all 0.2s ease",
                }}
                onMouseEnter={e => { if (filter !== f) { e.currentTarget.style.background = "rgba(40,40,40,0.6)"; e.currentTarget.style.color = "#fff"; } }}
                onMouseLeave={e => { if (filter !== f) { e.currentTarget.style.background = "rgba(25,25,25,0.4)"; e.currentTarget.style.color = "#999"; } }}
                >
                  {f === "all" ? `All (${alerts.length})` : `${SEV_CONFIG[f].label} (${alerts.filter(a => a.severity === f).length})`}
                </button>
              ))}
            </div>

            {/* Alert Cards */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {zoneCount === null && (
                <div className="glass-panel" style={{ padding: "24px", fontFamily: "var(--font-body)", fontSize: 14, color: "#aaa", textAlign: "center" }}>
                  <ServerWait />
                </div>
              )}
              {zoneCount !== null && alerts.length > 0 && filtered.length === 0 && filter !== "all" && (
                <div className="glass-panel" style={{ padding: "24px", fontFamily: "var(--font-body)", fontSize: 14, color: "#aaa", textAlign: "center" }}>
                  No {filter === "very_high" ? "Very High" : "High"} alerts this hour.
                </div>
              )}
              {zoneCount !== null && alerts.length === 0 && (
                <div className="glass-panel" style={{ padding: "24px", fontFamily: "var(--font-body)", fontSize: 14, color: "#aaa", textAlign: "center" }}>
                  No alerts predicted for this hour ({zoneCount} locations scored{zonesSample ? ", sample" : ""})
                </div>
              )}
              {filtered.map(alert => {
                const cfg = SEV_CONFIG[alert.severity];
                return (
                  <div key={alert.id} className="glass-card" style={{
                    background: `linear-gradient(90deg, ${cfg.bg} 0%, rgba(20,20,20,0.5) 100%)`,
                    border: `1px solid rgba(255,255,255,0.05)`,
                    padding: "24px",
                    transition: "all 0.3s cubic-bezier(0.25, 0, 0.1, 1)",
                    borderLeft: `4px solid ${cfg.color}`,
                    cursor: "pointer",
                  }}
                  onMouseEnter={e => { e.currentTarget.style.transform = "translateX(6px)"; e.currentTarget.style.boxShadow = `0 12px 32px ${cfg.bg.replace("0.08", "0.15")}`; e.currentTarget.style.borderColor = `rgba(255,255,255,0.15)`; }}
                  onMouseLeave={e => { e.currentTarget.style.transform = "translateX(0)"; e.currentTarget.style.boxShadow = "0 4px 16px rgba(0, 0, 0, 0.2)"; e.currentTarget.style.borderColor = `rgba(255,255,255,0.05)`; }}
                  >
                    <div style={{ display: "flex", alignItems: "flex-start", gap: 16 }}>
                      <div style={{ fontSize: 22, flexShrink: 0, marginTop: 2 }}>{cfg.icon}</div>
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 6, flexWrap: "wrap" }}>
                          <span style={{ fontFamily: "var(--font-condensed)", fontSize: 9, fontWeight: 700, letterSpacing: "0.14em", textTransform: "uppercase", color: cfg.color, padding: "3px 8px", border: `1px solid ${cfg.color}` }}>
                            {cfg.label}
                          </span>
                          <span style={{ fontFamily: "var(--font-condensed)", fontSize: 10, color: "#555" }}>{alert.mode} · {alert.location}</span>
                          {/* Always label samples so they never look like real data. */}
                          {(alert.active || !alert.source) && (
                            <span style={{ display: "flex", alignItems: "center", gap: 4, marginLeft: "auto" }}>
                              <span style={{ width: 6, height: 6, borderRadius: "50%", background: cfg.color, animation: "live-pulse 1.4s ease-in-out infinite" }} />
                              <span style={{ fontFamily: "var(--font-condensed)", fontSize: 9, color: cfg.color, letterSpacing: "0.1em" }}>{sourceLabel(alert)}</span>
                            </span>
                          )}
                        </div>
                        <div style={{ fontFamily: "var(--font-heading)", fontSize: 15, fontWeight: 700, color: "#fff", marginBottom: 6 }}>{alert.title}</div>
                        <div style={{ fontFamily: "var(--font-body)", fontSize: 13, color: "#888", lineHeight: 1.6, marginBottom: 12 }}>{alert.desc}</div>
                        <div style={{ display: "flex", alignItems: "center", gap: 20, flexWrap: "wrap", marginTop: 4 }}>
                          {/* Crowd meter */}
                          <div style={{ display: "flex", alignItems: "center", gap: 12, flex: 1, minWidth: 160 }}>
                            <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "#777", flexShrink: 0 }}>CROWD</span>
                            <div style={{ flex: 1, height: 6, background: "rgba(0,0,0,0.4)", borderRadius: 3, overflow: "hidden", border: "1px solid rgba(255,255,255,0.05)" }}>
                              <div style={{ height: "100%", width: `${alert.crowd}%`, background: cfg.color, transition: "width 1s cubic-bezier(0.25, 0, 0.1, 1)", borderRadius: 3, boxShadow: `0 0 8px ${cfg.color}` }} />
                            </div>
                            <span style={{ fontFamily: "var(--font-heading)", fontSize: 14, fontWeight: 800, color: cfg.color, flexShrink: 0 }}>{alert.crowd}%</span>
                          </div>
                          <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "#555" }}>{alert.time}</span>
                          <Link href="/commuter" style={{ fontFamily: "var(--font-condensed)", fontSize: 10, fontWeight: 700, letterSpacing: "0.08em", color: "var(--color-accent)", textDecoration: "none", textTransform: "uppercase" }}>
                            Get Alternative →
                          </Link>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* SIDEBAR */}
          <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
            {/* Report Crowd */}
            <div className="glass-panel" style={{ padding: "24px" }}>
              <div style={{ fontFamily: "var(--font-condensed)", fontSize: 11, fontWeight: 700, letterSpacing: "0.14em", textTransform: "uppercase", color: "#888", marginBottom: 6 }}>— Report Crowd</div>
              <div style={{ fontFamily: "var(--font-heading)", fontSize: 18, fontWeight: 700, color: "#fff", marginBottom: 20 }}>Report What You See</div>
              <textarea
                value={userReport}
                onChange={e => setUserReport(e.target.value)}
                placeholder="e.g. Massive crowd at Borivali platform 4, trains delayed..."
                style={{ width: "100%", height: "90px", background: "rgba(0,0,0,0.4)", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 8, padding: "14px", color: "#fff", fontFamily: "var(--font-body)", fontSize: 14, marginBottom: 16, outline: "none", boxSizing: "border-box", resize: "none", transition: "border 0.2s" }}
                onFocus={e => (e.target.style.borderColor = "var(--color-accent)")}
                onBlur={e => (e.target.style.borderColor = "rgba(255,255,255,0.1)")}
              />
              {submitted ? (
                <div style={{ padding: "14px 16px", background: reportSaved ? "rgba(34,197,94,0.15)" : "rgba(253,224,71,0.1)", border: `1px solid ${reportSaved ? "rgba(34,197,94,0.3)" : "rgba(253,224,71,0.3)"}`, borderRadius: 8, fontFamily: "var(--font-condensed)", fontSize: 13, color: reportSaved ? "#22C55E" : "#FDE047", letterSpacing: "0.08em", textAlign: "center", fontWeight: 700 }}>
                  {reportSaved ? "✓ Report saved" : "Report analyzed but not saved (reports table not set up)"}
                  {reportFallback && ` · ${FALLBACK_LABEL}`}
                </div>
              ) : (
                <button onClick={handleReport} disabled={!userReport} style={{ width: "100%", padding: "14px", background: userReport ? "var(--color-accent)" : "rgba(255,255,255,0.05)", border: "none", borderRadius: 8, color: userReport ? "#000" : "#666", fontFamily: "var(--font-condensed)", fontSize: 13, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", cursor: userReport ? "pointer" : "not-allowed", transition: "all 0.2s" }}>
                  Analyze & Submit →
                </button>
              )}
            </div>

            {/* Alert Stats */}
            <div className="glass-panel" style={{ padding: "24px" }}>
              <div style={{ fontFamily: "var(--font-condensed)", fontSize: 11, fontWeight: 700, letterSpacing: "0.14em", textTransform: "uppercase", color: "#888", marginBottom: 16 }}>— System Status</div>
              {[
                // From the last /compare result: real answer = Online, offline sample = Offline.
                { label: "Backend", value: zoneCount === null ? "Checking…" : zonesSample ? "Offline (sample data)" : "Online", color: zoneCount === null ? "#888" : zonesSample ? "#FDE047" : "#22C55E" },
                { label: "Data Feed", value: zonesSample ? "Sample data · retrying every 10s" : "Model predictions · polled every 10s", color: "#60A5FA" },
                { label: "Zones Scored", value: zoneCount === null ? "—" : `${zoneCount}${zonesSample ? " (sample)" : ""}`, color: "#ccc" },
              ].map(s => (
                <div key={s.label} style={{ display: "flex", justifyContent: "space-between", padding: "12px 0", borderBottom: "1px solid rgba(255,255,255,0.05)" }}>
                  <span style={{ fontFamily: "var(--font-condensed)", fontSize: 12, color: "#aaa", letterSpacing: "0.06em" }}>{s.label}</span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: s.color }}>{s.value}</span>
                </div>
              ))}
            </div>

            {/* Quick Nav */}
            <div className="glass-panel" style={{ padding: "24px" }}>
              <div style={{ fontFamily: "var(--font-condensed)", fontSize: 11, fontWeight: 700, letterSpacing: "0.14em", textTransform: "uppercase", color: "#888", marginBottom: 16 }}>— Navigate</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {[
                  { label: "Predict My Commute", href: "/commuter" },
                  { label: "View Crowd Analytics", href: "/analytics" },
                  { label: "Live Dashboard", href: "/dashboard" },
                  { label: "Open Map View", href: "/map" },
                ].map(n => (
                  <Link key={n.label} href={n.href} style={{ display: "block", padding: "12px 16px", background: "rgba(0,0,0,0.3)", borderRadius: 6, border: "1px solid rgba(255,255,255,0.03)", fontFamily: "var(--font-condensed)", fontSize: 12, color: "#aaa", textDecoration: "none", letterSpacing: "0.06em", transition: "all 0.2s ease" }}
                    onMouseEnter={e => { e.currentTarget.style.background = "rgba(40,40,40,0.6)"; e.currentTarget.style.color = "#fff"; e.currentTarget.style.borderColor = "rgba(255,255,255,0.1)"; }}
                    onMouseLeave={e => { e.currentTarget.style.background = "rgba(0,0,0,0.3)"; e.currentTarget.style.color = "#aaa"; e.currentTarget.style.borderColor = "rgba(255,255,255,0.03)"; }}
                  >{n.label} →</Link>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      <footer style={{ borderTop: "1px solid #1a1a1a", padding: "24px clamp(20px,5vw,64px)", display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "#444" }}>© 2026 ForeVia — Team ForeVia</span>
        <div style={{ display: "flex", gap: 24 }}>
          {["Home","Dashboard","Commuter","Analytics"].map(l => (
            <Link key={l} href={l === "Home" ? "/" : `/${l.toLowerCase()}`} style={{ fontFamily: "var(--font-condensed)", fontSize: 11, color: "#444", textDecoration: "none", letterSpacing: "0.08em", textTransform: "uppercase" }}
              onMouseEnter={e => (e.currentTarget.style.color = "var(--color-accent)")}
              onMouseLeave={e => (e.currentTarget.style.color = "#444")}>{l}</Link>
          ))}
        </div>
      </footer>
    </div>
  );
}

"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import maplibregl from "maplibre-gl";

import { Card } from "@/components/Card";
import { Badge } from "@/components/Badge";
import { decodePolyline } from "@/lib/polyline";
import type { ExecuteResult, MetaResponse, ExecutionEvent } from "@/lib/types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

function downloadText(filename: string, text: string, mime: string) {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function pctFromEvent(e: ExecutionEvent, subtasksCount: number, researchDone: number) {
  switch (e.event) {
    case "planning_start":
      return 5;
    case "planning_complete":
      return 20;
    case "research_complete": {
      const total = Math.max(1, subtasksCount);
      const pct = 20 + Math.round(50 * (researchDone / total));
      return Math.min(70, pct);
    }
    case "synthesis_start":
      return 75;
    case "synthesis_complete":
      return 85;
    case "critique_start":
      return 90;
    case "critique_complete":
      return 95;
    case "revision_research_start":
      return 92;
    case "revision_research_complete":
      return 94;
    default:
      return null;
  }
}

export default function Page() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [request, setRequest] = useState("");

  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState("idle");
  const [streamText, setStreamText] = useState("");

  const [result, setResult] = useState<ExecuteResult | null>(null);
  const [vizMd, setVizMd] = useState<string>("");

  const [activeTab, setActiveTab] = useState<"plan" | "log" | "research" | "critique" | "raw">("plan");

  const [subtasksCount, setSubtasksCount] = useState(0);
  const [researchDone, setResearchDone] = useState(0);

  const mapRef = useRef<HTMLDivElement | null>(null);
  const mapInstance = useRef<maplibregl.Map | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    fetch(`${API_BASE}/meta`)
      .then((r) => r.json())
      .then((m) => setMeta(m))
      .catch(() => setMeta(null));
  }, []);

  const routes = useMemo(() => {
    const rr = result?.research_results ?? [];
    const items: Array<{
      origin?: string;
      destination?: string;
      distance?: string;
      duration?: string;
      polyline?: string;
      label?: string;
      dayRange?: string;
    }> = [];
    for (const r of rr) {
      for (const tc of (r?.tool_calls ?? []) as any[]) {
        if (tc?.tool === "get_directions") {
          const tr = tc?.result ?? {};
          if (tr.success && tr.polyline) {
            const args = tc?.arguments ?? {};
            items.push({
              origin: tr.origin,
              destination: tr.destination,
              distance: tr.distance,
              duration: tr.duration,
              polyline: tr.polyline,
              label: args.route_label,
              dayRange: args.day_range
            });
          }
        }
      }
    }
    // de-dup by origin->destination
    const seen = new Set<string>();
    return items.filter((x) => {
      const k = `${x.origin ?? ""} -> ${x.destination ?? ""}`;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
  }, [result]);

  const [routeMode, setRouteMode] = useState<"overview" | "segment">("overview");
  const [selectedRoute, setSelectedRoute] = useState(0);

  const activePolyline = useMemo(() => {
    if (!routes.length) return "";
    if (routeMode === "segment") return routes[Math.min(selectedRoute, routes.length - 1)]?.polyline ?? "";
    // overview: just focus map center using first polyline (layers will include all)
    return routes[0]?.polyline ?? "";
  }, [routes, routeMode, selectedRoute]);

  // Map init/update (supports overview with multiple segments)
  useEffect(() => {
    if (!mapRef.current) return;
    if (!activePolyline) return;

    const coords = decodePolyline(activePolyline);
    if (!coords.length) return;
    const line = {
      type: "Feature",
      geometry: {
        type: "LineString",
        coordinates: coords.map(([lat, lng]) => [lng, lat])
      },
      properties: {}
    } as const;

    if (!mapInstance.current) {
      const map = new maplibregl.Map({
        container: mapRef.current,
        style: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        center: line.geometry.coordinates[Math.floor(line.geometry.coordinates.length / 2)] as any,
        zoom: 12
      });
      map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
      map.on("load", () => {
        map.addSource("route", { type: "geojson", data: line as any });
        map.addLayer({
          id: "route-line",
          type: "line",
          source: "route",
          paint: { "line-color": "#1E88E5", "line-width": 5, "line-opacity": 0.9 }
        });

        // Overview layers (multi segments)
        map.addSource("routes", {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] } as any
        });
        map.addLayer({
          id: "routes-multi",
          type: "line",
          source: "routes",
          paint: {
            "line-color": ["get", "color"],
            "line-width": 4,
            "line-opacity": 0.75
          }
        });
      });
      mapInstance.current = map;
    } else {
      const map = mapInstance.current;
      const src = map.getSource("route") as any;
      if (src?.setData) src.setData(line as any);
    }

    // Update multi routes source when in overview
    const map = mapInstance.current;
    if (map && map.isStyleLoaded()) {
      const srcMulti = map.getSource("routes") as any;
      if (srcMulti?.setData) {
        const palette = ["#22c55e", "#06b6d4", "#a78bfa", "#f59e0b", "#f43f5e", "#60a5fa"];
        const features = routes
          .filter((r) => r.polyline)
          .slice(0, 6)
          .map((r, idx) => {
            const pts = decodePolyline(r.polyline as string).map(([lat, lng]) => [lng, lat]);
            return {
              type: "Feature",
              geometry: { type: "LineString", coordinates: pts },
              properties: { color: palette[idx % palette.length] }
            };
          });
        srcMulti.setData({ type: "FeatureCollection", features } as any);
      }
    }
  }, [activePolyline, routes]);

  // Ticket/booking links are now expected inline in the markdown output (no separate panel).

  async function run() {
    if (!request.trim()) return;
    setRunning(true);
    setProgress(0);
    setStage("connecting");
    setStreamText("");
    setResult(null);
    setVizMd("");
    setActiveTab("plan");
    setSubtasksCount(0);
    setResearchDone(0);

    const wsUrl = API_BASE.replace("http://", "ws://").replace("https://", "wss://") + "/ws/execute";
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      setStage("running");
      ws.send(JSON.stringify({ request }));
    };

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "start") return;
        if (msg.type === "reset") {
          setStreamText("");
          return;
        }
        if (msg.type === "delta") {
          setStreamText((t) => t + (msg.data ?? ""));
          return;
        }
        if (msg.type === "event") {
          const e = msg.data as ExecutionEvent;
          if (e.event === "planning_complete") {
            const c = Number((e.data as any)?.subtasks_count ?? 0);
            setSubtasksCount(c);
            setResearchDone(0);
            setProgress(20);
          }
          if (e.event === "research_complete") {
            setResearchDone((x) => x + 1);
          }
          const pct = pctFromEvent(e, subtasksCount, researchDone + (e.event === "research_complete" ? 1 : 0));
          if (pct != null) setProgress(pct);
          return;
        }
        if (msg.type === "result") {
          setProgress(100);
          setResult(msg.data as ExecuteResult);
          setVizMd(msg.visualization_report_md ?? "");
          setStage("done");
          setRunning(false);
          ws.close();
          return;
        }
        if (msg.type === "error") {
          setStage("error");
          setRunning(false);
          ws.close();
          alert(msg.error ?? "Unknown error");
          return;
        }
      } catch {
        // ignore
      }
    };

    ws.onerror = () => {
      setStage("error");
      setRunning(false);
    };
  }

  const sources = result?.sources ?? [];

  return (
    <div className="mx-auto grid max-w-[1400px] grid-cols-12 gap-6 px-6 py-8">
      {/* Sidebar */}
      <div className="col-span-12 lg:col-span-4">
        <Card className="p-6">
          <div className="flex items-center justify-between">
            <div className="text-xl font-semibold tracking-tight">⚙️ Settings</div>
            <Badge tone={meta ? "green" : "amber"}>{meta ? "API Ready" : "No Meta"}</Badge>
          </div>

          <div className="mt-6 space-y-4">
            <div className="rounded-xl border border-slate-800 bg-slate-950/30 p-4">
              <div className="text-sm font-semibold text-slate-200">🤖 Model</div>
              <div className="mt-2 text-sm text-slate-300">
                <div>Model: {meta?.model ?? "-"}</div>
                <div>Temperature: {meta?.temperature ?? "-"}</div>
                <div>Max Tokens: {meta?.max_tokens ?? "-"}</div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950/30 p-4">
              <div className="text-sm font-semibold text-slate-200">🛠️ Tools</div>
              <div className="mt-2 flex flex-wrap gap-2">
                {(meta?.tools ?? []).map((t) => (
                  <Badge key={t} tone="blue">
                    {t}
                  </Badge>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950/30 p-4">
              <div className="text-sm font-semibold text-slate-200">💡 Examples</div>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-300">
                <li>Plan a 3-day trip to New York</li>
                <li>Get transit directions from Times Square to the Statue of Liberty ferry terminal</li>
                <li>Search the web for 3 ramen restaurants in Manhattan</li>
              </ul>
            </div>
          </div>
        </Card>
      </div>

      {/* Main */}
      <div className="col-span-12 lg:col-span-8 space-y-6">
        <Card className="p-6">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-2xl font-semibold tracking-tight">🤖 Multi-Agent Task Planner</div>
              <div className="mt-1 text-sm text-slate-300">
                Streaming output • Progress by phase • Map visualization • One-click export
              </div>
            </div>
            <Badge tone={running ? "amber" : stage === "done" ? "green" : "slate"}>{running ? "Running" : stage}</Badge>
          </div>

          <div className="mt-6">
            <textarea
              value={request}
              onChange={(e) => setRequest(e.target.value)}
              placeholder="Example: Plan a 3-day trip to New York with a budget of $2000"
              className="h-28 w-full resize-none rounded-xl border border-slate-800 bg-slate-950/40 px-4 py-3 text-sm text-slate-100 outline-none ring-0 focus:border-blue-500/70"
            />

            <div className="mt-4 flex items-center gap-3">
              <button
                onClick={run}
                disabled={running}
                className="rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-soft hover:bg-blue-500 disabled:opacity-60"
              >
                🚀 Execute Task
              </button>

              <div className="flex-1">
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-2 rounded-full bg-gradient-to-r from-blue-500 to-cyan-400 transition-all"
                    style={{ width: `${progress}%` }}
                  />
                </div>
                <div className="mt-2 text-xs text-slate-400">Progress: {progress}%</div>
              </div>
            </div>
          </div>
        </Card>

        {/* Output (single panel): streaming during run, final after complete */}
        <Card className="p-6">
          <div className="flex items-center justify-between">
            <div className="text-sm font-semibold text-slate-200">
              📋 Output {running ? <span className="text-slate-400">(streaming)</span> : null}
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => {
                  if (fileInputRef.current) fileInputRef.current.click();
                }}
                className="rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-900"
              >
                Load JSON
              </button>
              <button
                disabled={!result?.final_output}
                onClick={() => downloadText("final_output.md", result?.final_output ?? "", "text/markdown")}
                className="rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-900 disabled:opacity-50"
              >
                Download MD
              </button>
              <button
                disabled={!result}
                onClick={() => downloadText("result.json", JSON.stringify(result, null, 2), "application/json")}
                className="rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-900 disabled:opacity-50"
              >
                Download JSON
              </button>
              <button
                disabled={!vizMd}
                onClick={() => downloadText("visualization_report.md", vizMd, "text/markdown")}
                className="rounded-lg border border-slate-800 bg-slate-950/40 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-900 disabled:opacity-50"
              >
                Download Report
              </button>
            </div>
          </div>

          {/* Hidden file input for loading saved JSON results */}
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            className="hidden"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              try {
                const text = await file.text();
                const parsed = JSON.parse(text);
                // Two formats supported:
                // 1) Raw ExecuteResult JSON (what "Download JSON" saves)
                // 2) Wrapper { result, visualization_report_md } (from REST /execute)
                let loadedResult: ExecuteResult | null = null;
                let loadedViz = "";
                if (parsed && typeof parsed === "object" && "result" in parsed) {
                  loadedResult = (parsed as any).result as ExecuteResult;
                  loadedViz = (parsed as any).visualization_report_md ?? "";
                } else {
                  loadedResult = parsed as ExecuteResult;
                  loadedViz = (parsed as any).visualization_report_md ?? "";
                }
                if (!loadedResult) return;
                setResult(loadedResult);
                setVizMd(loadedViz || "");
                setStage("done");
                setRunning(false);
                setProgress(100);
                setStreamText("");
                setActiveTab("plan");
                setRequest(loadedResult.user_request ?? "");
                const subtasks = (loadedResult.plan as any)?.subtasks ?? [];
                setSubtasksCount(Array.isArray(subtasks) ? subtasks.length : 0);
                setResearchDone(((loadedResult.research_results ?? []) as any[]).length);
              } catch (err) {
                console.error("Failed to load JSON result", err);
                alert("Failed to load JSON result. Please select a valid JSON file exported from this app.");
              } finally {
                // reset input so the same file can be selected again if needed
                if (fileInputRef.current) {
                  fileInputRef.current.value = "";
                }
              }
            }}
          />

          <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/40 p-5">
            {running && streamText ? (
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                className="prose prose-invert prose-slate max-w-none leading-relaxed prose-headings:text-slate-50 prose-strong:text-slate-50 prose-a:text-blue-300 prose-a:no-underline hover:prose-a:underline prose-code:text-slate-100"
              >
                {streamText}
              </ReactMarkdown>
            ) : result?.final_output ? (
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                className="prose prose-invert prose-slate max-w-none leading-relaxed prose-headings:text-slate-50 prose-strong:text-slate-50 prose-a:text-blue-300 prose-a:no-underline hover:prose-a:underline prose-code:text-slate-100"
              >
                {result.final_output}
              </ReactMarkdown>
            ) : (
              <div className="text-sm text-slate-400">Run a task to see the final output here.</div>
            )}
          </div>

          {sources.length > 0 && (
            <div className="mt-4">
              <div className="text-sm font-semibold text-slate-200">📚 Sources</div>
              <div className="mt-2 flex flex-wrap gap-2">
                {sources.map((s) => (
                  <Badge key={s} tone="green">
                    {s}
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </Card>

        {/* Ticket/booking links are rendered inline inside the markdown output */}

        {/* Map */}
        {routes.length > 0 && (
          <Card className="p-6">
            <div className="flex items-center justify-between">
              <div className="text-sm font-semibold text-slate-200">🗺️ Route Map</div>
              <div className="flex items-center gap-2">
                <Badge tone="blue">get_directions</Badge>
                {routes.length > 1 ? <Badge tone="green">multi-segment</Badge> : null}
              </div>
            </div>
            {routes.length > 1 && (
              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  onClick={() => setRouteMode("overview")}
                  className={
                    "rounded-xl px-3 py-2 text-xs font-semibold " +
                    (routeMode === "overview"
                      ? "bg-blue-600 text-white"
                      : "border border-slate-800 bg-slate-950/40 text-slate-200 hover:bg-slate-900")
                  }
                >
                  Overview (key routes)
                </button>
                <button
                  onClick={() => setRouteMode("segment")}
                  className={
                    "rounded-xl px-3 py-2 text-xs font-semibold " +
                    (routeMode === "segment"
                      ? "bg-blue-600 text-white"
                      : "border border-slate-800 bg-slate-950/40 text-slate-200 hover:bg-slate-900")
                  }
                >
                  Focus a segment
                </button>
                {routeMode === "segment" && (
                  <select
                    value={selectedRoute}
                    onChange={(e) => setSelectedRoute(Number(e.target.value))}
                    className="rounded-xl border border-slate-800 bg-slate-950/40 px-3 py-2 text-xs text-slate-100"
                  >
                    {routes.map((r, idx) => (
                      <option key={idx} value={idx}>
                        {(r.label ?? `${r.origin} → ${r.destination}`)} {r.dayRange ? `· ${r.dayRange}` : ""} ({r.duration})
                      </option>
                    ))}
                  </select>
                )}
              </div>
            )}
            <div className="mt-4 overflow-hidden rounded-2xl border border-slate-800">
              <div ref={mapRef} className="h-[420px] w-full" />
            </div>
            {routes.length > 1 && (
              <div className="mt-4 grid gap-3 md:grid-cols-2">
                {routes.slice(0, 6).map((r, idx) => (
                  <button
                    key={idx}
                    onClick={() => {
                      setRouteMode("segment");
                      setSelectedRoute(idx);
                    }}
                    className="text-left rounded-xl border border-slate-800 bg-slate-950/40 p-4 hover:bg-slate-900"
                  >
                    <div className="text-sm font-semibold text-slate-100">
                      {r.label ?? `${r.origin} → ${r.destination}`}
                    </div>
                    <div className="mt-1 text-xs text-slate-300">
                      {r.dayRange ? `${r.dayRange} · ` : ""}
                      {r.distance} · {r.duration}
                    </div>
                    <div className="mt-2 text-xs text-slate-400">Click to focus this segment</div>
                  </button>
                ))}
              </div>
            )}
          </Card>
        )}

        {/* Map fallback message */}
        {result && routes.length === 0 && (
          <Card className="p-6">
            <div className="flex items-center justify-between">
              <div className="text-sm font-semibold text-slate-200">🗺️ Route Map</div>
              <Badge tone="amber">No routes</Badge>
            </div>
            <div className="mt-3 text-sm text-slate-300">
              No Google Maps routes were returned (no <code>get_directions</code> polyline found in tool results).
              With the latest backend, route tasks should be auto-added when your prompt mentions routes/commuting/map.
              If this still happens, check the Plan tab for <code>type: \"routing\"</code> tasks and verify the backend was restarted.
            </div>
          </Card>
        )}

        {/* Tabs */}
        <Card className="p-6">
          <div className="flex flex-wrap gap-2">
            {(
              [
                ["plan", "📊 Plan"],
                ["log", "📝 Execution Log"],
                ["research", "🔍 Research Results"],
                ["critique", "🧐 Critique"],
                ["raw", "💾 Raw Data"]
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                onClick={() => setActiveTab(k)}
                className={
                  "rounded-xl px-3 py-2 text-xs font-semibold " +
                  (activeTab === k
                    ? "bg-blue-600 text-white"
                    : "border border-slate-800 bg-slate-950/40 text-slate-200 hover:bg-slate-900")
                }
              >
                {label}
              </button>
            ))}
          </div>

          <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/40 p-4 text-xs text-slate-100">
            {!result ? (
              <div className="text-slate-400">No result yet.</div>
            ) : activeTab === "plan" ? (
              <pre className="whitespace-pre-wrap">{JSON.stringify(result.plan ?? {}, null, 2)}</pre>
            ) : activeTab === "log" ? (
              <pre className="whitespace-pre-wrap">{JSON.stringify(result.execution_log ?? [], null, 2)}</pre>
            ) : activeTab === "research" ? (
              <pre className="whitespace-pre-wrap">{JSON.stringify(result.research_results ?? [], null, 2)}</pre>
            ) : activeTab === "critique" ? (
              <pre className="whitespace-pre-wrap">
                {JSON.stringify({ critique: result.critique, revisions: result.revisions }, null, 2)}
              </pre>
            ) : (
              <pre className="whitespace-pre-wrap">{JSON.stringify(result, null, 2)}</pre>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}



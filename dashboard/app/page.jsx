"use client";

import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

const PALETTE = ["#6c8cff", "#ff9f5b", "#5bd6a0", "#e36cc0", "#d6cf5b", "#8b5bff"];

function SegmentCards({ segments }) {
  return (
    <div className="cards">
      {segments.map((s) => (
        <div className="card" key={s.segment}>
          <div className="name">{s.name}</div>
          <div className="metric"><span>customers</span><span>{s.n_customers}</span></div>
          <div className="metric"><span>recency (days)</span><span>{s.recency_days.toFixed(0)}</span></div>
          <div className="metric"><span>repeat purchases</span><span>{s.frequency.toFixed(0)}</span></div>
          <div className="metric"><span>monetary</span><span>${s.monetary.toFixed(0)}</span></div>
          <div className="metric"><span>median CLV</span><span>${s.predicted_clv.toFixed(0)}</span></div>
          {s.persona && <div className="persona">{s.persona}</div>}
        </div>
      ))}
    </div>
  );
}

function ProjectionScatter({ points }) {
  const segs = [...new Set(points.map((p) => p.segment))].sort();
  return (
    <ResponsiveContainer width="100%" height={360}>
      <ScatterChart>
        <CartesianGrid stroke="#262a36" />
        <XAxis dataKey="x" type="number" tick={{ fill: "#8b91a3", fontSize: 11 }} name="dim 1" />
        <YAxis dataKey="y" type="number" tick={{ fill: "#8b91a3", fontSize: 11 }} name="dim 2" />
        <ZAxis dataKey="clv" range={[20, 200]} name="CLV" />
        <Tooltip
          cursor={{ strokeDasharray: "3 3" }}
          contentStyle={{ background: "#181b24", border: "1px solid #262a36" }}
        />
        <Legend />
        {segs.map((seg, i) => (
          <Scatter
            key={seg}
            name={`segment ${seg}`}
            data={points.filter((p) => p.segment === seg)}
            fill={PALETTE[i % PALETTE.length]}
            fillOpacity={0.6}
          >
            {points.filter((p) => p.segment === seg).map((_, j) => (
              <Cell key={j} />
            ))}
          </Scatter>
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}

function CustomerLookup() {
  const [id, setId] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function lookup(e) {
    e.preventDefault();
    setError("");
    setResult(null);
    try {
      const r = await fetch(`/api/customer/${id.trim()}`);
      if (!r.ok) throw new Error("customer not found");
      setResult(await r.json());
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div>
      <form onSubmit={lookup}>
        <input
          placeholder="customer id (e.g. C00001)"
          value={id}
          onChange={(e) => setId(e.target.value)}
        />
      </form>
      {error && <p className="err">{error}</p>}
      {result && (
        <div className="lookup-result">
          <div><span>segment</span><span>{result.segment}</span></div>
          <div><span>RFM tier</span><span>{result.rfm_tier}</span></div>
          <div><span>recency (days)</span><span>{result.recency_days.toFixed(0)}</span></div>
          <div><span>frequency</span><span>{result.frequency}</span></div>
          <div><span>monetary</span><span>${result.monetary.toFixed(0)}</span></div>
          <div><span>predicted CLV</span><span>${result.predicted_clv.toFixed(2)}</span></div>
        </div>
      )}
    </div>
  );
}

export default function Page() {
  const [segments, setSegments] = useState([]);
  const [points, setPoints] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetch("/api/segments").then((r) => r.json()),
      fetch("/api/scatter?limit=3000").then((r) => r.json()),
    ])
      .then(([seg, sc]) => {
        setSegments(seg.segments);
        setPoints(sc.points);
      })
      .catch((e) => setError(e.message));
  }, []);

  return (
    <div>
      <header>
        <h1>SegmentIQ</h1>
        <p>RFM segmentation · KMeans/GMM · BG/NBD + Gamma-Gamma CLV</p>
      </header>
      <main>
        {error && <div className="panel wide err">{error}</div>}
        <div className="panel wide">
          <h2>Segments</h2>
          {segments.length ? <SegmentCards segments={segments} /> : <p className="muted">loading…</p>}
        </div>
        <div className="panel">
          <h2>Customer projection (color = segment, size = CLV)</h2>
          {points.length ? <ProjectionScatter points={points} /> : <p className="muted">loading…</p>}
        </div>
        <div className="panel">
          <h2>Customer lookup</h2>
          <CustomerLookup />
        </div>
      </main>
    </div>
  );
}

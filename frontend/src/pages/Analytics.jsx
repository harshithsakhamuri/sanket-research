import { CircleMarker, MapContainer, TileLayer, Tooltip as LTooltip } from "react-leaflet";
import { Bar, BarChart, CartesianGrid, ErrorBar, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, pct } from "../api";
import { PageTitle } from "../components/Layout";
import { Card, ErrorBox, Loading, Note, Table, useApi } from "../components/ui";

// District headquarters (approximate) for marker placement.
const COORDS = {
  Ahmedabad: [23.0225, 72.5714], Amreli: [21.6032, 71.2189], Anand: [22.5645, 72.9289], Banaskantha: [24.1724, 71.7451],
  Bharuch: [21.7051, 72.9959], Bhavnagar: [21.7645, 72.1519], Gandhinagar: [23.2156, 72.6369], Jamnagar: [22.4707, 70.0577],
  Junagadh: [21.5222, 70.4579], Kheda: [22.7506, 72.6828], Mehsana: [23.588, 72.3693], Morbi: [22.812, 70.832],
  Navsari: [20.9467, 72.952], Panchmahal: [22.7562, 73.5791], Patan: [23.8493, 72.1266], Rajkot: [22.3039, 70.8022],
  Sabarkantha: [23.8312, 72.9739], Surat: [21.1702, 72.8311], Vadodara: [22.3072, 73.1812], Valsad: [20.5992, 72.9342],
};
const SEQ = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"];
const GRAY = "#8c8b86";

function RateChart({ rows, keyName, overall, height }) {
  const data = rows.map((r) => ({ name: r[keyName], rate: r.rate, err: [r.rate - r.ci_low, r.ci_high - r.rate], n: r.n, lo: r.ci_low, hi: r.ci_high }))
    .sort((a, b) => b.rate - a.rate);
  return (
    <div style={{ height }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ left: 10, right: 30 }}>
          <CartesianGrid horizontal={false} stroke="#e6e5e0" />
          <XAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 11, fill: "#52514e" }} />
          <YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 11, fill: "#52514e" }}
            tickFormatter={(v) => `${v} (n=${data.find((d) => d.name === v)?.n})`} />
          <ReferenceLine x={overall} stroke="#52514e" strokeDasharray="3 3" />
          <Tooltip formatter={(_v, _n, p) => [`${pct(p.payload.rate)} (95% CI ${pct(p.payload.lo)}–${pct(p.payload.hi)}), n=${p.payload.n}`, "Delay rate"]} />
          <Bar dataKey="rate" fill="#2a78d6" radius={[0, 4, 4, 0]} barSize={12}>
            <ErrorBar dataKey="err" width={4} stroke="#0b0b0b" direction="x" />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function Analytics() {
  const d = useApi(() => api.get("/analytics/rates"));
  const b = useApi(() => api.get("/analytics/bottlenecks"));
  if (d.loading && !d.data) return <Loading />;
  if (d.error) return <ErrorBox error={d.error} />;
  const { district, stage, overall_rate } = d.data;
  const rates = district.rows.map((r) => r.rate);
  const lo = Math.min(...rates), hi = Math.max(...rates);
  const colour = (r) => (district.test.distinguishable_at_0_05 ? SEQ[Math.min(5, Math.floor(((r - lo) / (hi - lo + 1e-9)) * 6))] : GRAY);
  return (
    <div className="space-y-4">
      <PageTitle title="Analytics" subtitle={`Observed delay rates in the synthetic benchmark (overall ${pct(overall_rate)}), with 95% Wilson intervals`} />
      <div className="grid lg:grid-cols-2 gap-4">
        <Card title="District map" subtitle="Marker size ∝ projects; colour = observed delay rate">
          <div className={`mb-2 rounded-lg px-3 py-2 text-xs ${district.test.distinguishable_at_0_05 ? "bg-brand-50 text-brand-900" : "bg-amber-50 text-amber-900 border border-amber-200"}`}>
            {district.message}
          </div>
          <div className="h-[360px] rounded-lg overflow-hidden border border-line">
            <MapContainer center={[22.5, 71.8]} zoom={6.4} zoomSnap={0.2} scrollWheelZoom={false} style={{ height: "100%" }}>
              <TileLayer attribution='&copy; OpenStreetMap contributors' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
              {district.rows.filter((r) => COORDS[r.district]).map((r) => (
                <CircleMarker key={r.district} center={COORDS[r.district]} radius={6 + Math.sqrt(r.n) / 3}
                  pathOptions={{ color: "#ffffff", weight: 2, fillColor: colour(r.rate), fillOpacity: 0.9 }}>
                  <LTooltip>{r.district}: {pct(r.rate)} (95% CI {pct(r.ci_low)}–{pct(r.ci_high)}), n={r.n}</LTooltip>
                </CircleMarker>
              ))}
            </MapContainer>
          </div>
          {!district.test.distinguishable_at_0_05 && <Note>Markers are drawn in one neutral colour because the differences between districts are within sampling noise.</Note>}
        </Card>
        <Card title="Delay rate by district" subtitle="Bars with 95% CIs; dashed line = overall rate">
          <RateChart rows={district.rows} keyName="district" overall={overall_rate} height={470} />
        </Card>
      </div>
      <Card title="Delay rate by stage" subtitle={stage.message}>
        <RateChart rows={stage.rows} keyName="current_stage" overall={overall_rate} height={230} />
        {stage.warnings.map((w, i) => <div key={i} className="text-xs text-amber-800 mt-1">⚠ {w}</div>)}
      </Card>
      <Bottlenecks b={b} />
    </div>
  );
}

function Bottlenecks({ b }) {
  if (b.loading && !b.data) return <Loading />;
  if (b.error) return <Card title="Portfolio bottlenecks"><ErrorBox error={b.error} /></Card>;
  const { factors, meta } = b.data;
  const stages = [...new Set(factors.map((f) => f.stage))];
  const rows = stages.map((s) => {
    const fs = factors.filter((f) => f.stage === s);
    const o = { id: s, stage: s, n: fs[0].n_flagged, reliable: fs[0].reliable };
    fs.forEach((f) => { o[f.factor] = f.share_in_minimal_action_set; });
    return o;
  });
  const fnames = [...new Set(factors.map((f) => f.factor))];
  return (
    <Card title="Portfolio bottlenecks (descriptive)" subtitle={`${meta.scope}. Share of flagged projects whose minimal action set needs each factor.`}>
      <Table rows={rows} columns={[
        { key: "stage", label: "Stage", render: (r) => <span>{r.stage}{!r.reliable && <span className="text-amber-700" title="small sample"> *</span>}</span> },
        { key: "n", label: "Flagged n", align: "right" },
        ...fnames.map((f) => ({ key: f, label: f.replace(/_/g, " "), align: "right", render: (r) => pct(r[f], 0) })),
      ]} />
      <Note>* fewer than {meta.min_n_for_interpretation} flagged test projects: shown for completeness, not interpretable. Full-dataset stage sizes: {Object.entries(meta.stage_sizes_full_dataset).map(([k, v]) => `${k} ${v}`).join(", ")}. Source: results/bottlenecks.csv (make research).</Note>
    </Card>
  );
}

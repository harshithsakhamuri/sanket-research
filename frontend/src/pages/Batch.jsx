import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDate, num } from "../api";
import { PageTitle } from "../components/Layout";
import { Button, Card, ErrorBox, Note, Table, useApi } from "../components/ui";

const LEVEL = { stable: "text-emerald-700", moderate: "text-amber-700", significant: "text-red-700" };

export default function Batch() {
  const [file, setFile] = useState(null);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const list = useApi(() => api.get("/batches"));

  useEffect(() => {
    if (!res || !["pending", "running"].includes(res.advice_status)) return;
    const t = setInterval(async () => {
      const b = await api.get(`/batches/${res.id}`);
      setRes(b);
      if (!["pending", "running"].includes(b.advice_status)) list.reload();
    }, 2500);
    return () => clearInterval(t);
  }, [res]); // eslint-disable-line react-hooks/exhaustive-deps

  const upload = async (e) => {
    e.preventDefault();
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    setBusy(true); setErr(null); setRes(null);
    try { setRes(await api.upload("/batch", form)); list.reload(); } catch (e2) { setErr(e2); } finally { setBusy(false); }
  };

  return (
    <div className="space-y-4">
      <PageTitle title="Batch upload" subtitle="Validate, score and check drift for a CSV of projects" />
      <Card title="Upload CSV" subtitle="Required columns: district, current_stage, total_land_parcels, acquired_land_parcels, total_landowners, compensation_pending, legal_cases, documents_pending, approval_pending_days, objections_count, survey_completed_percent, previous_delay_days (project_id optional; derived fields are recomputed)">
        <form onSubmit={upload} className="flex flex-wrap items-center gap-2">
          <input type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files[0])} aria-label="CSV file" className="text-sm" />
          <Button type="submit" disabled={!file || busy}>{busy ? "Scoring…" : "Validate & score"}</Button>
        </form>
        <div className="mt-2"><ErrorBox error={err} /></div>
        {err?.details?.missing_columns && <p className="text-xs text-red-700 mt-1">Missing: {err.details.missing_columns.join(", ")}</p>}
      </Card>
      {res && <BatchResult b={res} />}
      <Card title="Previous batches">
        <Table rows={list.data || []} columns={[
          { key: "id", label: "#" }, { key: "created_at", label: "When", render: (r) => fmtDate(r.created_at) },
          { key: "filename", label: "File" }, { key: "n_valid", label: "Valid", align: "right" },
          { key: "n_invalid", label: "Rejected", align: "right" }, { key: "n_flagged", label: "Flagged", align: "right" },
          { key: "drift", label: "Drift", render: (r) => <span className={LEVEL[r.drift?.overall_level] || ""}>{r.drift?.overall_level ?? "—"}</span> },
          { key: "advice_status", label: "Advice" },
          { key: "dl", label: "", render: (r) => <button className="text-brand-600 hover:underline text-xs" onClick={() => api.download(`/batches/${r.id}/download`, "scored.csv")}>Scored CSV</button> },
        ]} empty="No batches yet." />
      </Card>
    </div>
  );
}

function BatchResult({ b }) {
  const v = b.validation;
  const drift = b.drift || {};
  const feats = Object.entries(drift.features || {}).sort((a, c) => c[1].psi - a[1].psi);
  return (
    <div className="grid lg:grid-cols-2 gap-4">
      <Card title={`Batch #${b.id}: validation report`} actions={
        <Button variant="secondary" onClick={() => api.download(`/batches/${b.id}/download`, "scored.csv")}>Download scored CSV</Button>}>
        <div className="text-sm space-y-1">
          <div>{v.n_rows} rows · <span className="text-emerald-700">{v.n_valid} valid</span> · <span className="text-red-700">{v.n_invalid} rejected</span> · {b.n_flagged} flagged</div>
          <div>Advice for flagged rows: <b>{b.advice_status}</b>{b.advice_status === "complete" ? ` (${b.advice_done})` : ""}</div>
          {v.warnings.map((w, i) => <div key={i} className="text-xs text-amber-800">⚠ {w}</div>)}
        </div>
        {v.row_errors.length > 0 && (
          <div className="mt-3 max-h-56 overflow-auto text-xs border border-line rounded-lg">
            <table className="min-w-full"><thead><tr className="text-left text-ink-2"><th className="px-2 py-1">CSV row</th><th className="px-2">Errors</th></tr></thead>
              <tbody>{v.row_errors.slice(0, 200).map((r) => <tr key={r.row} className="border-t border-line"><td className="px-2 py-1">{r.row}</td><td className="px-2">{r.errors.join("; ")}</td></tr>)}</tbody></table>
          </div>
        )}
        <Note>Rejected rows are never scored or silently corrected. <Link className="text-brand-600" to={`/history?batch=${b.id}`}>Rows appear in Prediction history.</Link></Note>
      </Card>
      <Card title="Drift vs training data" subtitle="Population stability index (PSI): < 0.10 stable, 0.10–0.25 moderate, ≥ 0.25 significant">
        <div className={`text-sm font-medium ${LEVEL[drift.overall_level] || ""}`}>Overall: {drift.overall_level ?? "—"} (max PSI {num(drift.max_psi, 3)})</div>
        {drift.small_batch_note && <div className="text-xs text-ink-3">{drift.small_batch_note}</div>}
        <div className="mt-2 grid grid-cols-2 gap-x-4 text-xs">
          {feats.map(([f, x]) => (
            <div key={f} className="flex justify-between border-b border-line/70 py-1">
              <span className="text-ink-2">{f}</span><span className={`tabular-nums ${LEVEL[x.level]}`}>{x.psi.toFixed(3)}</span>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

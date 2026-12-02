import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, fmtDate } from "../api";
import { useAuth } from "../auth";
import { PageTitle } from "../components/Layout";
import { Factors, Recourse, RiskSummary } from "../components/Assessment";
import { Button, Card, ErrorBox, Loading, Note, useApi } from "../components/ui";

export default function PredictionDetail() {
  const { id } = useParams();
  const { can } = useAuth();
  const d = useApi(() => api.get(`/predictions/${id}`), [id]);
  const [outcome, setOutcome] = useState("Yes");
  const [notes, setNotes] = useState("");
  const [err, setErr] = useState(null);
  const [saved, setSaved] = useState(false);
  if (d.loading && !d.data) return <Loading />;
  if (d.error) return <ErrorBox error={d.error} />;
  const p = d.data;
  const a = { ...p, conformal: { label: p.conformal_label } };
  const save = async () => {
    try { setErr(null); await api.post(`/predictions/${id}/outcome`, { outcome, notes }); setSaved(true); d.reload(); }
    catch (e) { setErr(e); }
  };
  return (
    <div className="space-y-4">
      <PageTitle title={`Assessment #${p.id}${p.project_id ? ` · ${p.project_id}` : ""}`}
        subtitle={`${p.district} · ${p.current_stage} · ${fmtDate(p.created_at)} by ${p.username}${p.batch_id ? ` · batch #${p.batch_id}` : ""}`}>
        <div className="flex gap-2">
          <Link to="/history" className="rounded-lg px-3 py-1.5 text-sm border border-line bg-white hover:bg-slate-50">Back</Link>
          <Button variant="secondary" onClick={() => api.download(`/predictions/${p.id}/report.pdf`, "report.pdf")}>PDF report</Button>
        </div>
      </PageTitle>
      <div className="grid lg:grid-cols-2 gap-4">
        <RiskSummary a={a} />
        <Factors factors={p.top_factors} />
      </div>
      {p.recourse ? <Recourse r={p.recourse} rules={p.rule_advice} stability={p.stability} />
        : p.flagged && <Card title="Recommended actions"><p className="text-sm text-ink-2">Advice for this batch row is still being computed.</p></Card>}
      <Card title="Real outcome (feedback)" subtitle="Recorded outcomes can be added to the training data by an admin (Models → Retrain)">
        {p.outcome ? (
          <p className="text-sm">Recorded outcome: <b>{p.outcome === "Yes" ? "Delayed" : "Not delayed"}</b> by {p.outcome_recorded_by} on {fmtDate(p.outcome_recorded_at)}{p.outcome_notes ? ` — ${p.outcome_notes}` : ""}</p>
        ) : <p className="text-sm text-ink-2">No outcome recorded yet.</p>}
        {can("admin", "officer") && (
          <div className="flex flex-wrap items-end gap-2 mt-3">
            <div><label className="label" htmlFor="oc">Outcome</label>
              <select id="oc" className="field w-40" value={outcome} onChange={(e) => setOutcome(e.target.value)}>
                <option value="Yes">Delayed</option><option value="No">Not delayed</option></select></div>
            <div className="flex-1 min-w-[200px]"><label className="label" htmlFor="notes">Notes</label>
              <input id="notes" className="field" value={notes} maxLength={2000} onChange={(e) => setNotes(e.target.value)} /></div>
            <Button onClick={save}>{p.outcome ? "Update outcome" : "Record outcome"}</Button>
          </div>
        )}
        {saved && <p className="text-xs text-emerald-700 mt-2">Saved.</p>}
        <ErrorBox error={err} />
        <Note>Outcomes for projects already in the original dataset, or duplicating a held-out row, are excluded from retraining to keep the test set clean.</Note>
      </Card>
    </div>
  );
}

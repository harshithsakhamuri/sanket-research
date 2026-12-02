import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, num, pct } from "../api";
import { useAuth } from "../auth";
import { Contours, Icon } from "../components/brand";
import { Button, Card, ErrorBox, Loading, Note, Stat, Table, TierBadge, useApi } from "../components/ui";

export default function Dashboard() {
  const d = useApi(() => api.get("/dashboard"));
  const { user, can } = useAuth();
  if (d.loading && !d.data) return <Loading />;
  if (d.error) return <ErrorBox error={d.error} />;
  const { dataset, model, predictions, drift, recent, settings } = d.data;
  const cv = model.cv;
  return (
    <div className="space-y-4">
      <section className="relative overflow-hidden rounded-3xl bg-brand-900 px-6 py-6 text-white shadow-lift sm:px-8 sm:py-7">
        <Contours className="absolute inset-0 h-full w-full" stroke="rgba(230,187,100,0.16)" />
        <div className="relative flex flex-wrap items-end justify-between gap-6">
          <div className="max-w-xl">
            <p className="eyebrow !text-gold-400">Portfolio overview</p>
            <h1 className="mt-1.5 font-display text-[28px] font-semibold leading-tight sm:text-[32px]">
              {user ? `Welcome, ${user.full_name || user.username}` : "Dashboard"}
            </h1>
            <p className="mt-2 text-sm text-brand-100/80">
              Model v{model.version} · {model.name}, {model.calibration}-calibrated · decision threshold {num(model.threshold, 3)} at cost ratio {settings.default_cost_ratio}:1
            </p>
          </div>
          <div className="flex gap-3">
            {can("admin", "officer") && <Link to="/predict" className="inline-flex items-center gap-2 rounded-xl bg-gold-500 px-4 py-2.5 text-sm font-bold text-brand-950 transition hover:bg-gold-400">
              <Icon name="target" className="w-4 h-4" /> Assess a project</Link>}
            {can("admin", "officer") && <Link to="/batch" className="inline-flex items-center gap-2 rounded-xl bg-white/10 px-4 py-2.5 text-sm font-semibold ring-1 ring-white/20 transition hover:bg-white/15">
              <Icon name="upload" className="w-4 h-4" /> Upload batch</Link>}
          </div>
        </div>
        <div className="relative mt-6 grid grid-cols-2 gap-px overflow-hidden rounded-2xl bg-white/10 ring-1 ring-white/10 sm:grid-cols-4">
          {[
            ["Assessments", predictions.total, `${predictions.flagged} flagged for action`],
            ["Flag rate", predictions.total ? pct(predictions.flagged / predictions.total) : "—", "of assessed projects"],
            ["Uncertain", predictions.total ? pct(predictions.uncertain / predictions.total) : "—", "conformal set has both outcomes"],
            ["Outcomes recorded", predictions.with_outcome, "feedback for retraining"],
          ].map(([k, v, h]) => (
            <div key={k} className="bg-brand-900/60 px-4 py-3 backdrop-blur-sm">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-brand-200/80">{k}</div>
              <div className="mt-1 font-display text-2xl font-semibold tabular-nums">{v}</div>
              <div className="text-[11px] text-brand-100/60">{h}</div>
            </div>
          ))}
        </div>
      </section>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <Stat icon="database" label="Benchmark records (synthetic)" value={dataset.n_rows.toLocaleString()} hint={`observed delay rate ${pct(dataset.delay_rate)}`} />
        <Stat icon="gauge" label="CV ROC-AUC (5×3)" value={cv ? num(cv.auc_mean, 3) : "—"} hint={cv ? `± ${num(cv.auc_std, 3)} · test ${num(model.test_auc, 3)}` : ""} />
        <Stat icon="scale" accent="gold" label="Calibration error (test)" value={num(model.test_ece, 3)} hint={`ECE · Brier ${num(model.test_brier, 3)}`} />
        <Stat icon="shield" accent="gold" label="Conformal coverage" value={pct(model.conformal_coverage)} hint="target 90% on held-out projects" />
      </div>
      {drift && drift.level && drift.level !== "stable" && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          ⚠ Latest batch #{drift.batch_id}: {drift.level} population shift (max PSI {num(drift.max_psi, 3)}).
          <ul className="list-disc ml-5 text-xs mt-1">{drift.warnings.slice(0, 4).map((w, i) => <li key={i}>{w}</li>)}</ul>
        </div>
      )}
      <FixFirst defaultCapacity={settings.default_capacity} />
      <Card title="Recent assessments">
        <Table rows={recent} columns={[
          { key: "id", label: "#", render: (r) => <Link className="text-brand-600 hover:underline" to={`/history/${r.id}`}>{r.id}</Link> },
          { key: "project_id", label: "Project" }, { key: "district", label: "District" },
          { key: "probability", label: "Risk", align: "right", render: (r) => pct(r.probability) },
          { key: "risk_tier", label: "Tier", render: (r) => <TierBadge tier={r.risk_tier} /> },
        ]} empty="No assessments yet — use Predict or Batch upload." />
      </Card>
    </div>
  );
}

function FixFirst({ defaultCapacity }) {
  const [cap, setCap] = useState(defaultCapacity);
  const [budget, setBudget] = useState("");
  const [res, setRes] = useState(null);
  const [err, setErr] = useState(null);
  const run = async () => {
    try {
      setErr(null);
      setRes(await api.post("/prioritise", { capacity: Number(cap), effort_budget: budget === "" ? null : Number(budget) }));
    } catch (e) { setErr(e); }
  };
  useEffect(() => { run(); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, []);
  return (
    <Card title="Fix first" subtitle="Which flagged projects give the largest model-estimated risk reduction per unit of effort?"
      actions={<div className="flex flex-wrap items-end gap-2">
        <div><label className="label" htmlFor="cap">Officer capacity N</label>
          <input id="cap" type="number" min={1} className="field w-24" value={cap} onChange={(e) => setCap(e.target.value)} /></div>
        <div><label className="label" htmlFor="bud">Effort budget (optional)</label>
          <input id="bud" type="number" min={0} step="0.5" className="field w-28" value={budget} onChange={(e) => setBudget(e.target.value)} /></div>
        <Button onClick={run}>Rank</Button>
      </div>}>
      <ErrorBox error={err} />
      {res && (
        <>
          <div className="grid sm:grid-cols-2 gap-3 mb-3">
            {[["fix_first", "Fix-first (gain per effort)"], ["risk_only", "Risk-only ranking"]].map(([k, lab]) => (
              <div key={k} className={`rounded-lg border px-3 py-2 ${k === "fix_first" ? "border-brand-300 bg-brand-50" : "border-line"}`}>
                <div className="text-xs text-ink-2">{lab}</div>
                <div className="text-lg font-semibold tabular-nums">{res[k].expected_delays_averted.toFixed(2)} <span className="text-xs font-normal text-ink-2">model-estimated delays averted</span></div>
                <div className="text-xs text-ink-2">{res[k].n_selected} projects · effort {res[k].effort_used.toFixed(2)} · {res[k].projects_below_threshold} brought below threshold</div>
              </div>
            ))}
          </div>
          <Table rows={res.fix_first.projects} columns={[
            { key: "project_id", label: "Project", render: (r) => <Link className="text-brand-600 hover:underline" to={`/history/${r.prediction_id}`}>{r.project_id || `#${r.prediction_id}`}</Link> },
            { key: "district", label: "District" }, { key: "stage", label: "Stage" },
            { key: "risk", label: "Risk", align: "right", render: (r) => pct(r.risk) },
            { key: "new_risk", label: "After plan", align: "right", render: (r) => pct(r.new_risk) },
            { key: "effort", label: "Effort", align: "right", render: (r) => r.effort.toFixed(2) },
            { key: "actions", label: "Plan", render: (r) => <span className="text-xs">{r.actions.join("; ")}</span> },
          ]} empty={res.n_pending_advice ? `Advice still being computed for ${res.n_pending_advice} projects…` : "No flagged projects with advice yet. Assess projects or upload a batch."} />
          <Note>{res.n_flagged_with_advice} flagged projects with advice in the tracked portfolio (latest assessment per project).
            {res.n_pending_advice > 0 && ` ${res.n_pending_advice} still pending.`} {res.note}</Note>
        </>
      )}
    </Card>
  );
}

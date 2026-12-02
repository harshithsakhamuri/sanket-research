import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, pct, num } from "../api";
import { PageTitle } from "../components/Layout";
import { Factors, Recourse, RiskSummary } from "../components/Assessment";
import { Button, Card, ErrorBox, Loading, Note, TierBadge, useApi } from "../components/ui";

const NUMERIC_INPUTS = [
  "total_land_parcels", "acquired_land_parcels", "total_landowners", "compensation_pending", "legal_cases",
  "documents_pending", "approval_pending_days", "objections_count", "survey_completed_percent", "previous_delay_days",
];

function blank(schema) {
  const f = { project_id: "", district: schema.categories.district[0], current_stage: schema.categories.current_stage[0] };
  for (const k of NUMERIC_INPUTS) f[k] = Math.round(schema.ranges[k].median * 10) / 10;
  if (f.acquired_land_parcels > f.total_land_parcels) f.acquired_land_parcels = f.total_land_parcels;
  return f;
}

function payload(form) {
  const out = { ...form };
  for (const k of NUMERIC_INPUTS) out[k] = k === "survey_completed_percent" ? Number(form[k]) : Math.round(Number(form[k]));
  return out;
}

export default function Predict() {
  const schema = useApi(() => api.get("/schema"));
  const [form, setForm] = useState(null);
  const [ratio, setRatio] = useState(null);
  const [margin, setMargin] = useState(null);
  const [result, setResult] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (schema.data && !form) {
      setForm(blank(schema.data));
      setRatio(schema.data.settings.default_cost_ratio);
      setMargin(schema.data.settings.safety_margin);
    }
  }, [schema.data, form]);

  if (schema.loading && !schema.data) return <Loading />;
  if (schema.error) return <ErrorBox error={schema.error} />;
  if (!form) return <Loading />;
  const s = schema.data;
  const set = (k, v) => setForm((f) => ({ ...f, [k]: v }));

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true); setErr(null);
    try { setResult(await api.post("/predict", { ...payload(form), cost_ratio: Number(ratio), safety_margin: Number(margin) })); }
    catch (e2) { setErr(e2); } finally { setBusy(false); }
  };

  return (
    <div className="space-y-4">
      <PageTitle title="Predict & advise" subtitle="Calibrated risk, conformal uncertainty, and the smallest feasible action set" />
      <form onSubmit={submit} className="bg-white border border-line rounded-xl p-4 sm:p-5 space-y-4">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div><label className="label" htmlFor="pid">Project ID (optional)</label>
            <input id="pid" className="field" value={form.project_id} onChange={(e) => set("project_id", e.target.value)} maxLength={64} /></div>
          <div><label className="label" htmlFor="district">District</label>
            <select id="district" className="field" value={form.district} onChange={(e) => set("district", e.target.value)}>
              {s.categories.district.map((d) => <option key={d}>{d}</option>)}</select></div>
          <div><label className="label" htmlFor="stage">Current stage</label>
            <select id="stage" className="field" value={form.current_stage} onChange={(e) => set("current_stage", e.target.value)}>
              {s.categories.current_stage.map((d) => <option key={d}>{d}</option>)}</select></div>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
          {NUMERIC_INPUTS.map((k) => (
            <div key={k}><label className="label" htmlFor={k}>{s.labels[k]}{s.actionable[k] ? "" : " 🔒"}</label>
              <input id={k} type="number" className="field" min={0} max={k === "survey_completed_percent" ? 100 : undefined}
                step={k === "survey_completed_percent" ? 0.1 : 1} value={form[k]} onChange={(e) => set(k, e.target.value)} required /></div>
          ))}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
          <div><label className="label" htmlFor="ratio">Cost ratio (missed delay : false alarm) — {ratio}:1</label>
            <input id="ratio" type="range" min={0.25} max={10} step={0.25} value={ratio} onChange={(e) => setRatio(e.target.value)} className="w-full" /></div>
          <div><label className="label" htmlFor="margin">Safety margin below threshold — {Number(margin).toFixed(3)}</label>
            <input id="margin" type="range" min={0} max={0.15} step={0.005} value={margin} onChange={(e) => setMargin(e.target.value)} className="w-full" /></div>
          <div className="flex gap-2">
            <Button type="submit" disabled={busy}>{busy ? "Assessing…" : "Assess project"}</Button>
            <Button type="button" variant="secondary" onClick={() => { setForm(blank(s)); setResult(null); }}>Reset</Button>
          </div>
        </div>
        <Note>🔒 = immutable for advice (district, stage, total parcels, landowners, previous delay). Pending parcels and land-pending % are always recomputed from parcel counts.</Note>
        <ErrorBox error={err} />
      </form>

      {result && (
        <>
          <div className="flex flex-wrap gap-2 justify-end">
            <Button variant="secondary" onClick={() => api.download(`/predictions/${result.id}/report.pdf`, "report.pdf")}>Download PDF report</Button>
            <Link to={`/history/${result.id}`} className="rounded-lg px-3 py-1.5 text-sm border border-line bg-white hover:bg-slate-50">Open record / record outcome</Link>
          </div>
          <div className="grid lg:grid-cols-2 gap-4">
            <RiskSummary a={result} />
            <Factors factors={result.top_factors} />
          </div>
          <Recourse r={result.recourse} rules={result.rule_advice} stability={result.stability} />
          <WhatIf base={result.input} schema={s} ratio={ratio} recourse={result.recourse} />
        </>
      )}
    </div>
  );
}

function WhatIf({ base, schema, ratio, recourse }) {
  const actionable = Object.keys(schema.actionable);
  const [vals, setVals] = useState(() => Object.fromEntries(actionable.map((k) => [k, base[k]])));
  const [live, setLive] = useState(null);
  const [err, setErr] = useState(null);
  const timer = useRef();
  const bounds = useMemo(() => ({
    acquired_land_parcels: [0, base.total_land_parcels, 1],
    survey_completed_percent: [0, 100, 0.1],
    compensation_pending: [0, Math.max(base.compensation_pending, schema.ranges.compensation_pending.max), 1],
    legal_cases: [0, Math.max(base.legal_cases, schema.ranges.legal_cases.max), 1],
    documents_pending: [0, Math.max(base.documents_pending, schema.ranges.documents_pending.max), 1],
    objections_count: [0, Math.max(base.objections_count, schema.ranges.objections_count.max), 1],
    approval_pending_days: [0, Math.max(base.approval_pending_days, schema.ranges.approval_pending_days.max), 1],
  }), [base, schema]);

  useEffect(() => {
    clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      try {
        const body = { ...base, ...vals, cost_ratio: Number(ratio) };
        delete body.pending_land_parcels; delete body.land_pending_percent;
        setLive(await api.post("/predict/whatif", body)); setErr(null);
      } catch (e) { setErr(e); }
    }, 200);
    return () => clearTimeout(timer.current);
  }, [vals, base, ratio]);

  const applyPlan = () => {
    if (!recourse?.counterfactual) return;
    setVals(Object.fromEntries(actionable.map((k) => [k, recourse.counterfactual[k]])));
  };

  return (
    <Card title="What-if simulator" subtitle="Move actionable fields; immutable fields stay locked. Nothing is saved."
      actions={<div className="flex gap-2">
        {recourse?.actions?.length > 0 && <Button variant="secondary" onClick={applyPlan}>Load recommended plan</Button>}
        <Button variant="secondary" onClick={() => setVals(Object.fromEntries(actionable.map((k) => [k, base[k]])))}>Reset</Button>
      </div>}>
      <div className="grid md:grid-cols-[1fr_220px] gap-5">
        <div className="grid sm:grid-cols-2 gap-x-6 gap-y-3">
          {actionable.map((k) => {
            const [lo, hi, step] = bounds[k];
            return (
              <div key={k}>
                <label className="label !flex w-full justify-between gap-2" htmlFor={`wi-${k}`}><span>{schema.labels[k]}</span>
                  <span className="tabular-nums text-ink">{vals[k]}{vals[k] !== base[k] && <span className="text-ink-3"> (was {base[k]})</span>}</span></label>
                <input id={`wi-${k}`} type="range" min={lo} max={hi} step={step} value={vals[k]} className="w-full"
                  onChange={(e) => setVals((v) => ({ ...v, [k]: Number(e.target.value) }))} />
              </div>
            );
          })}
          <div className="sm:col-span-2 text-xs text-ink-3">
            Locked: {schema.immutable.map((k) => `${schema.labels[k]} = ${base[k]}`).join(" · ")}
          </div>
        </div>
        <div className="rounded-xl bg-brand-50 border border-brand-100 p-4 self-start">
          <div className="text-xs text-ink-2">Live model-estimated risk</div>
          <div className="text-3xl font-semibold tabular-nums mt-1">{live ? pct(live.probability) : "…"}</div>
          {live && <div className="mt-2 space-y-1 text-sm">
            <TierBadge tier={live.risk_tier} />
            <div className={live.flagged ? "text-red-700" : "text-emerald-700"}>{live.flagged ? "Above" : "Below"} threshold {num(live.threshold, 3)}</div>
            <div className="text-xs text-ink-2">Conformal: {live.conformal_label}</div>
          </div>}
          <ErrorBox error={err} />
        </div>
      </div>
    </Card>
  );
}

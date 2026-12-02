import { useEffect, useState } from "react";
import { api, fmtDate, num, pct } from "../api";
import { PageTitle } from "../components/Layout";
import { Card, ErrorBox, Loading, Note, Table, useApi } from "../components/ui";

const FIG_TITLES = {
  advice_validity_effort: "Advice validity and effort by method", robustness: "Advice robustness across retrained models",
  fixfirst_curve: "Fix-first vs risk-only", fixfirst_capacity: "Delays averted vs capacity", risk_vs_effort: "Risk vs effort of minimal plan",
  auc_benchmark: "CV benchmark", calibration_curve: "Calibration", conformal_coverage: "Conformal coverage",
  decision_curve: "Decision curve", tier_delay_rate: "Observed delay rate by tier", stability: "Stability under retraining",
  shap_summary: "SHAP summary", learning_curve: "Learning curve", lodo_auc: "Leave-one-district-out",
};

const OFFICIAL_FIG_TITLES = {
  snapshot_check: "Calendar check: past-deadline vs not-yet-due projects", reliability: "Reliability (test split)",
  risk_ranking: "Share of delayed projects captured by the top-ranked", conformal_coverage: "Conformal coverage",
  loso_auc: "Leave-one-sector-out ROC-AUC", shap_summary: "SHAP importance (sanction-time features)",
};
const OFFICIAL_STUDY_LABELS = { june2024: "June 2024", oct2026: "October 2026", oct2026_nyd: "October 2026, not yet due" };

function Figure({ name, path, title }) {
  const [src, setSrc] = useState(null);
  const label = title || FIG_TITLES[name] || name;
  useEffect(() => {
    let url;
    api.imageUrl(path || `/research/figures/${name}`).then((u) => { url = u; setSrc(u); }).catch(() => {});
    return () => url && URL.revokeObjectURL(url);
  }, [name, path]);
  return (
    <figure className="bg-white border border-line rounded-xl p-3">
      <figcaption className="text-xs font-medium text-ink-2 mb-2">{label}</figcaption>
      {src ? <img src={src} alt={label} className="w-full" /> : <Loading text="Loading figure…" />}
    </figure>
  );
}

function PaperTable({ table }) {
  const cols = Object.entries(table.columns);
  const rows = table.rows.map((r, i) => ({ id: i, label: r.label.trim(), ...Object.fromEntries(cols.map(([k]) => [k, r.cells[k]])) }));
  return (
    <Table rows={rows} columns={[
      { key: "label", label: "Quantity" },
      ...cols.map(([k, lbl]) => ({
        key: k, label: lbl, align: "right",
        render: (r) => <span title={(r[k]?.sources || []).join("\n") + (r[k]?.formula ? `\n(${r[k].formula})` : "")}>{r[k]?.display ?? "—"}</span>,
      })),
    ]} />
  );
}

function OfficialValidation() {
  const d = useApi(() => api.get("/research/official"));
  const [study, setStudy] = useState("oct2026_nyd");
  if (d.loading && !d.data) return <Loading />;
  if (d.error) {
    return (
      <Card title="Validation on official MoSPI reports">
        <p className="text-sm">{d.error.status === 404 ? <>Not run yet. Run <code>python -m research.mospi.run_all --study all</code>.</> : d.error.message}</p>
      </Card>
    );
  }
  const r = d.data;
  const fact = (key) => r.facts.find((f) => f.key === key)?.display ?? "—";
  const figs = r.figures?.[study] || [];
  return (
    <>
      <Card title="Official data: prediction on MoSPI reports"
        subtitle="Primary evidence. Prediction layer re-fitted on sanction-time fields of the MoSPI Flash Reports (central-sector infrastructure projects of Rs 150 crore and above). Hover a value to see its source file.">
        <PaperTable table={r.table_results} />
        <Note>
          Labels are the schedule status printed at the report date, not final outcomes. Past-deadline projects are almost always
          delayed ({fact("june2024_due_rate")} in June 2024, {fact("oct2026_due_rate")} in October 2026), so the rule "original month
          has passed" is the baseline to beat: the model is ahead of it by {fact("june2024_model_minus_rule")} and{" "}
          {fact("oct2026_model_minus_rule")} ROC-AUC (paired bootstrap), a small margin. On projects not yet due, the top 10% by risk
          hold {fact("nyd_top10_lift")} the random share of rescheduled projects, but the cost-tuned threshold flags only{" "}
          {fact("nyd_flagged")} (precision, recall, F1: {fact("nyd_precision_recall_f1")}): use the ranking, not the fixed threshold,
          at this low base rate. Recourse is not applied: the reports contain no field an officer can change. These models are
          separate from the app's production model. All risks are model-estimated.
        </Note>
      </Card>
      <Card title="Official data sources" subtitle="Extracted from the published PDFs and checked against the reports' own summary tables.">
        <PaperTable table={r.table_sources} />
        {r.june2024_label_diagnostic && (
          <Note>June 2024 label: of {r.june2024_label_diagnostic.n_due} past-deadline projects, {r.june2024_label_diagnostic.n_due_labelled_not_delayed} keep
            anticipated = original completion and are labelled not delayed.</Note>
        )}
      </Card>
      <Card title="Official-report figures" actions={
        <select className="text-sm border border-line rounded-lg px-2 py-1" value={study} onChange={(e) => setStudy(e.target.value)}>
          {Object.entries(OFFICIAL_STUDY_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>}>
        {figs.length === 0 ? <p className="text-sm text-ink-3">No figures for this study.</p> : (
          <div className="grid md:grid-cols-2 gap-4">
            {figs.map((f) => <Figure key={`${study}-${f}`} name={f} path={`/research/official/figures/${study}/${f}`} title={OFFICIAL_FIG_TITLES[f]} />)}
          </div>
        )}
      </Card>
    </>
  );
}

export default function Evidence() {
  const d = useApi(() => api.get("/research/summary"));
  if (d.loading && !d.data) return <Loading />;
  if (d.error) return <ErrorBox error={d.error} />;
  const r = d.data;
  if (!r.advice_audit) return <Card title="Research evidence"><p className="text-sm">No research results yet. Run <code>make research</code>.</p></Card>;
  const a = r.advice_audit;
  return (
    <div className="space-y-4">
      <PageTitle title="Research evidence" subtitle={`Generated by make research · ${r.run_manifest ? fmtDate(r.run_manifest.finished_at) : ""} · seed ${r.run_manifest?.seed ?? "—"}`} />
      <OfficialValidation />
      <Card title="Synthetic benchmark" className="border-gold-400">
        <p className="text-sm text-ink-2">Everything below is computed on the 10,000-record synthetic benchmark (unknown generating process;
          see <code>Data/PROVENANCE.md</code>). It shows how recourse, tiers and fix-first behave on artificial data. It is not evidence
          about real projects or that the advice works in practice.</p>
      </Card>
      <Card title={`Advice audit (synthetic): ${a.n_flagged_test_projects} flagged test projects`} subtitle="Does following the advice lower the model-estimated risk, at what effort, and does it survive retraining?">
        <Table rows={a.summary.map((s) => ({ ...s, id: s.method }))} columns={[
          { key: "label", label: "Method", render: (s) => <span className={s.method.startsWith("ours") ? "font-semibold text-brand-700" : ""}>{s.label}</span> },
          { key: "validity", label: "Validity", align: "right", render: (s) => pct(s.validity) },
          { key: "median_effort", label: "Median effort", align: "right", render: (s) => num(s.median_effort, 2) },
          { key: "mean_features_changed", label: "Fields changed", align: "right", render: (s) => num(s.mean_features_changed, 2) },
          { key: "plausible_rate", label: "Plausible", align: "right", render: (s) => pct(s.plausible_rate) },
          { key: "immutable_violation_rate", label: "Immutable viol.", align: "right", render: (s) => pct(s.immutable_violation_rate) },
          { key: "robustness", label: "Robustness", align: "right", render: (s) => pct(s.robustness) },
        ]} />
        <Note>Old rule-based advice clears the threshold for {pct(a.old_rule_advice_clears_threshold.rule_minimum)} (minimum compliance) and {pct(a.old_rule_advice_clears_threshold.rule_full)} (backlog fully cleared) of flagged projects. All values are model-estimated.</Note>
      </Card>
      {r.summary_md && (
        <Card title="Synthetic benchmark: headline metrics (each with its source file)">
          <pre className="text-[11px] leading-snug overflow-auto max-h-96 whitespace-pre">{r.summary_md}</pre>
        </Card>
      )}
      <div className="grid md:grid-cols-2 gap-4">
        {r.figures.map((f) => <Figure key={f} name={f} />)}
      </div>
    </div>
  );
}

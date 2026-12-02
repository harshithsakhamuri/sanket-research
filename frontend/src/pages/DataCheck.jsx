import { api, pct } from "../api";
import { PageTitle } from "../components/Layout";
import { Card, ErrorBox, Loading, Stat, Table, useApi } from "../components/ui";

export default function DataCheck() {
  const d = useApi(() => api.get("/data/check"));
  if (d.loading && !d.data) return <Loading />;
  if (d.error) return <ErrorBox error={d.error} />;
  const r = d.data;
  const viol = Object.entries(r.logical_violations);
  return (
    <div className="space-y-4">
      <PageTitle title="Data check" subtitle={`${r.data_path} · SHA-256 ${r.data_sha256.slice(0, 16)}…`} />
      {r.data_origin_note && <Card title="Data origin"><p className="text-sm whitespace-pre-wrap">{r.data_origin_note}</p></Card>}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <Stat label="Rows" value={r.n_rows.toLocaleString()} hint={`${r.n_columns} columns`} />
        <Stat label="Missing values" value={r.total_missing} />
        <Stat label="Duplicate rows" value={r.duplicate_rows} hint={`${r.duplicate_project_ids} duplicate ids`} />
        <Stat label="Delayed" value={pct(r.class_balance.delay_rate)} hint={`${r.class_balance.delayed} / ${r.n_rows}`} />
        <Stat label="Districts" value={r.n_districts} />
      </div>
      {r.stage_warnings.length > 0 && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          {r.stage_warnings.map((w, i) => <div key={i}>⚠ {w}</div>)}
        </div>
      )}
      <div className="grid lg:grid-cols-2 gap-4">
        <Card title="Logical checks" subtitle="Rows violating identities or bounds">
          <Table rows={viol.map(([k, v]) => ({ id: k, check: k.replace(/_/g, " "), count: v }))} columns={[
            { key: "check", label: "Check" },
            { key: "count", label: "Violations", align: "right", render: (x) => <span className={x.count ? "text-red-700 font-medium" : "text-emerald-700"}>{x.count}</span> },
          ]} />
        </Card>
        <Card title="Per stage" subtitle={`χ² p = ${r.stage_test.p_value.toExponential(2)}, Cramér's V = ${r.stage_test.cramers_v.toFixed(3)}`}>
          <Table rows={r.per_stage.map((x) => ({ ...x, id: x.current_stage }))} columns={[
            { key: "current_stage", label: "Stage" }, { key: "n", label: "n", align: "right" },
            { key: "rate", label: "Delay rate", align: "right", render: (x) => pct(x.rate) },
            { key: "ci", label: "95% CI", align: "right", render: (x) => `${pct(x.ci_low)}–${pct(x.ci_high)}` },
          ]} />
        </Card>
      </div>
      <Card title="Per district" subtitle={`χ² p = ${r.district_test.p_value.toFixed(3)}, Cramér's V = ${r.district_test.cramers_v.toFixed(3)} — ${r.district_test.distinguishable_at_0_05 ? "rates differ" : "differences not statistically distinguishable"}`}>
        <Table rows={r.per_district.map((x) => ({ ...x, id: x.district }))} columns={[
          { key: "district", label: "District" }, { key: "n", label: "n", align: "right" },
          { key: "rate", label: "Delay rate", align: "right", render: (x) => pct(x.rate) },
          { key: "ci", label: "95% CI", align: "right", render: (x) => `${pct(x.ci_low)}–${pct(x.ci_high)}` },
        ]} />
      </Card>
      <Card title="Numeric summary">
        <Table rows={r.numeric_summary.map((x) => ({ ...x, id: x.feature }))} columns={[
          { key: "feature", label: "Feature" },
          ...["mean", "std", "min", "25%", "50%", "75%", "max"].map((k) => ({ key: k, label: k, align: "right" })),
        ]} />
      </Card>
    </div>
  );
}

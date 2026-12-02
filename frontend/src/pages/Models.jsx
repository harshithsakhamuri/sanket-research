import { useEffect, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, fmtDate, num, pct } from "../api";
import { useAuth } from "../auth";
import { PageTitle } from "../components/Layout";
import { Button, Card, ErrorBox, Loading, Note, Table, useApi } from "../components/ui";

export default function Models() {
  const { can } = useAuth();
  const list = useApi(() => api.get("/models"));
  const [sel, setSel] = useState(null);
  const active = list.data?.find((m) => m.is_active);
  const version = sel ?? active?.version;
  const detail = useApi(() => (version ? api.get(`/models/${version}`) : Promise.resolve(null)), [version]);
  if (list.loading && !list.data) return <Loading />;
  if (list.error) return <ErrorBox error={list.error} />;
  return (
    <div className="space-y-4">
      <PageTitle title="Models" subtitle="Versions, CV comparison, calibration, conformal settings and model cards" />
      <Card title="Versions" actions={can("admin") && <Retrain onDone={() => list.reload()} />}>
        <Table rows={list.data.map((m) => ({ ...m, id: m.version }))} onRowClick={(r) => setSel(r.version)} columns={[
          { key: "version", label: "Version", render: (r) => <span className={r.version === version ? "font-semibold text-brand-700" : ""}>v{r.version}</span> },
          { key: "is_active", label: "Status", render: (r) => (r.is_active ? <span className="text-emerald-700 font-medium">active</span> : "—") },
          { key: "model_name", label: "Model" }, { key: "created_at", label: "Trained", render: (r) => fmtDate(r.created_at) },
          { key: "created_by", label: "By" }, { key: "n_feedback_rows", label: "Feedback rows", align: "right" },
          { key: "auc", label: "Test AUC", align: "right", render: (r) => num(r.metrics.test_auc, 4) },
          { key: "brier", label: "Brier", align: "right", render: (r) => num(r.metrics.test_brier, 4) },
          { key: "act", label: "", render: (r) => can("admin") && !r.is_active && (
            <Button variant="secondary" onClick={async (e) => { e.stopPropagation(); await api.post(`/models/${r.version}/activate`); list.reload(); }}>Activate (rollback)</Button>) },
        ]} />
        <Note>Test-split metrics of different versions are comparable: feedback rows are only ever added to the training split.</Note>
      </Card>
      {detail.error && <ErrorBox error={detail.error} />}
      {detail.data && <Detail m={detail.data} />}
    </div>
  );
}

function Retrain({ onDone }) {
  const [job, setJob] = useState(null);
  const [err, setErr] = useState(null);
  const [fb, setFb] = useState(null);
  useEffect(() => { api.get("/feedback/summary").then(setFb).catch(() => {}); }, []);
  useEffect(() => {
    if (!job || !["queued", "running"].includes(job.status)) return;
    const t = setInterval(async () => {
      const j = await api.get(`/models/jobs/${job.id ?? job.job_id}`);
      setJob(j);
      if (!["queued", "running"].includes(j.status)) onDone();
    }, 3000);
    return () => clearInterval(t);
  }, [job, onDone]);
  const start = async () => {
    try { setErr(null); setJob(await api.post("/models/retrain", { include_feedback: true, activate: true })); }
    catch (e) { setErr(e); }
  };
  return (
    <div className="text-right">
      <Button onClick={start} disabled={job && ["queued", "running"].includes(job.status)}>Retrain (dataset + feedback)</Button>
      {fb && <div className="text-[11px] text-ink-3 mt-1">{fb.usable_rows} usable feedback rows</div>}
      {job && <div className="text-xs mt-1">Job {job.id ?? job.job_id}: {job.status}{job.version ? ` → v${job.version}` : ""}{job.error ? ` (${job.error})` : ""}</div>}
      <ErrorBox error={err} />
    </div>
  );
}

function Detail({ m }) {
  const t = m.test;
  const cm = m.confusion_matrix;
  const rel = t.reliability.filter((r) => r.count > 0).map((r) => ({ x: r.mean_predicted, calibrated: r.observed_rate }));
  const relU = t.reliability_uncalibrated.filter((r) => r.count > 0).map((r) => ({ x: r.mean_predicted, uncalibrated: r.observed_rate }));
  return (
    <>
      <div className="grid lg:grid-cols-3 gap-4">
        <Card title={`v${m.version}: ${m.metadata.model_label}`} subtitle={m.metadata.selection_rule}
          actions={<div className="flex gap-2">
            <Button variant="secondary" onClick={() => api.download(`/models/${m.version}/card.json`, `model_card_v${m.version}.json`)}>Card JSON</Button>
            <Button variant="secondary" onClick={() => api.download(`/models/${m.version}/card.md`, `model_card_v${m.version}.md`)}>Card MD</Button>
          </div>}>
          <dl className="grid grid-cols-2 gap-y-1 text-sm">
            <dt className="text-ink-2">Test ROC-AUC</dt><dd className="tabular-nums">{num(t.auc, 4)}</dd>
            <dt className="text-ink-2">Test PR-AUC</dt><dd className="tabular-nums">{num(t.pr_auc, 4)}</dd>
            <dt className="text-ink-2">Brier / ECE</dt><dd className="tabular-nums">{num(t.brier, 4)} / {num(t.ece, 4)}</dd>
            <dt className="text-ink-2">Calibration</dt><dd>{m.calibration.chosen} (CV Brier)</dd>
            <dt className="text-ink-2">Threshold</dt><dd className="tabular-nums">{num(m.threshold.threshold, 3)} @ ratio {m.threshold.cost_ratio}</dd>
            <dt className="text-ink-2">Tiers</dt><dd className="tabular-nums">Low &lt;{num(m.tiers.low, 3)}, Critical ≥{num(m.tiers.critical, 3)}</dd>
            <dt className="text-ink-2">Conformal</dt><dd className="tabular-nums">α={m.conformal.alpha}, cov {pct(t.conformal.coverage)}, size {num(t.conformal.mean_set_size, 2)}</dd>
            <dt className="text-ink-2">Data SHA-256</dt><dd className="text-[11px] break-all">{m.data_sha256}</dd>
          </dl>
        </Card>
        <Card title="Confusion matrix (test)" subtitle={`At threshold ${num(m.threshold.threshold, 3)}`}>
          <div className="grid grid-cols-[auto_1fr_1fr] gap-1 text-sm text-center">
            <div /><div className="text-xs text-ink-2">Pred. no delay</div><div className="text-xs text-ink-2">Pred. delay</div>
            <div className="text-xs text-ink-2 self-center text-right pr-2">Actual no delay</div>
            <div className="rounded-lg bg-brand-50 py-4 font-semibold tabular-nums">{cm.tn}</div>
            <div className="rounded-lg bg-orange-50 py-4 font-semibold tabular-nums">{cm.fp}</div>
            <div className="text-xs text-ink-2 self-center text-right pr-2">Actual delay</div>
            <div className="rounded-lg bg-orange-50 py-4 font-semibold tabular-nums">{cm.fn}</div>
            <div className="rounded-lg bg-brand-50 py-4 font-semibold tabular-nums">{cm.tp}</div>
          </div>
          <div className="text-xs text-ink-2 mt-2">Recall {pct(t.at_default_threshold.recall)} · precision {pct(t.at_default_threshold.precision)} · F2 {num(t.at_default_threshold.f2, 3)}</div>
        </Card>
        <Card title="Reliability (test)" subtitle="Observed delay rate vs mean prediction">
          <div className="h-56">
            <ResponsiveContainer>
              <LineChart margin={{ right: 10 }}>
                <CartesianGrid stroke="#e6e5e0" />
                <XAxis type="number" dataKey="x" domain={[0, 1]} tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(v) => num(v, 3)} labelFormatter={(v) => `pred ${num(v, 3)}`} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line data={[{ x: 0, ideal: 0 }, { x: 1, ideal: 1 }]} dataKey="ideal" stroke="#8c8b86" strokeDasharray="4 4" dot={false} name="Perfect" isAnimationActive={false} />
                <Line data={relU} dataKey="uncalibrated" stroke="#eb6834" name="Uncalibrated" dot={{ r: 3 }} isAnimationActive={false} />
                <Line data={rel} dataKey="calibrated" stroke="#2a78d6" strokeWidth={2} name="Calibrated" dot={{ r: 4 }} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
      {m.benchmark && (
        <Card title="CV comparison (repeated stratified 5×3)" subtitle="The production family is the highest mean ROC-AUC; see Research evidence for significance tests">
          <Table rows={m.benchmark.map((r) => ({ ...r, id: r.model }))} columns={[
            { key: "label", label: "Model", render: (r) => <span className={r.model === m.model_name ? "font-semibold text-brand-700" : ""}>{r.label}</span> },
            ...["auc", "pr_auc", "f1", "f2", "brier", "ece"].map((k) => ({
              key: k, label: k.toUpperCase().replace("_", "-"), align: "right",
              render: (r) => `${num(r[`${k}_mean`], 3)} ± ${num(r[`${k}_std`], 3)}`,
            })),
          ]} />
        </Card>
      )}
      <Card title="Cost ratio → threshold (validation-tuned)">
        <Table rows={m.threshold_table.map((r) => ({ ...r, id: r.cost_ratio }))} columns={[
          { key: "cost_ratio", label: "Missed delay : false alarm" },
          { key: "threshold", label: "Tuned threshold", align: "right", render: (r) => num(r.threshold, 3) },
          { key: "bayes_threshold", label: "Bayes 1/(1+r)", align: "right", render: (r) => num(r.bayes_threshold, 3) },
          { key: "validation_expected_cost", label: "Validation cost / project", align: "right", render: (r) => num(r.validation_expected_cost, 3) },
        ]} />
      </Card>
    </>
  );
}

import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { pct, num } from "../api";
import { Card, ConformalBadge, Note, StabilityBadge, TierBadge } from "./ui";

const BLUE = "#2a78d6";
const ORANGE = "#eb6834";

export function RiskSummary({ a }) {
  return (
    <Card title="Model-estimated delay risk" subtitle={`Model v${a.model_version} · calibrated probability`}>
      <div className="flex flex-wrap items-end gap-x-8 gap-y-3">
        <div>
          <div className="text-4xl font-semibold tabular-nums text-ink">{pct(a.probability)}</div>
          <div className="text-xs text-ink-2 mt-1">delay probability</div>
        </div>
        <div className="space-y-1.5 text-sm">
          <div className="flex items-center gap-2"><span className="text-ink-2 w-28">Risk tier</span><TierBadge tier={a.risk_tier} /></div>
          <div className="flex items-center gap-2"><span className="text-ink-2 w-28">Decision</span>
            <span className={`font-medium ${a.flagged ? "text-red-700" : "text-emerald-700"}`}>{a.flagged ? "Flag for action" : "Below threshold"}</span></div>
          <div className="flex items-center gap-2"><span className="text-ink-2 w-28">Conformal (90%)</span><ConformalBadge label={a.conformal?.label ?? a.conformal_label} /></div>
        </div>
        <div className="text-xs text-ink-2 space-y-0.5">
          <div>Threshold {num(a.threshold, 3)} for cost ratio {a.cost_ratio}:1</div>
          <div>(missed delay vs false alarm, tuned on validation)</div>
        </div>
      </div>
      {(a.warnings || []).length > 0 && (
        <div className="mt-3 text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
          {a.warnings.map((w, i) => <div key={i}>⚠ {w}</div>)}
        </div>
      )}
      <Note>"Uncertain" means the 90% conformal prediction set contains both outcomes: the data cannot separate them for this project.</Note>
    </Card>
  );
}

export function Factors({ factors }) {
  if (!factors?.length) return null;
  const data = factors.map((f) => ({ name: f.label, value: f.shap, raw: f.value, dir: f.direction }));
  return (
    <Card title="Top factors" subtitle="SHAP contribution to the model's log-odds (+ raises risk)">
      <div style={{ height: 36 * data.length + 30 }}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ left: 8, right: 24 }}>
            <XAxis type="number" tick={{ fontSize: 11, fill: "#52514e" }} />
            <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 11, fill: "#52514e" }} />
            <ReferenceLine x={0} stroke="#8c8b86" />
            <Tooltip formatter={(v, _n, p) => [`${Number(v).toFixed(3)} (value ${p.payload.raw})`, p.payload.dir]} />
            <Bar dataKey="value" radius={4} barSize={14}>
              {data.map((d, i) => <Cell key={i} fill={d.value > 0 ? ORANGE : BLUE} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="flex gap-4 text-xs text-ink-2 mt-1">
        <span><span className="inline-block w-2.5 h-2.5 rounded-sm mr-1" style={{ background: ORANGE }} />raises risk</span>
        <span><span className="inline-block w-2.5 h-2.5 rounded-sm mr-1" style={{ background: BLUE }} />lowers risk</span>
      </div>
    </Card>
  );
}

export function Recourse({ r, rules, stability }) {
  if (!r) return null;
  if (r.status === "not_flagged")
    return <Card title="Recommended actions"><p className="text-sm text-ink-2">The model-estimated risk is below the decision threshold, so no action set is needed.</p></Card>;
  return (
    <Card title="Recommended actions (model-estimated)"
      subtitle="Smallest-effort feasible plan; only actionable fields move, only in feasible directions"
      actions={<StabilityBadge stability={stability} />}>
      {r.status === "infeasible" && (
        <div className="mb-3 text-xs text-red-800 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
          No feasible action set brings the model-estimated risk below the threshold. The plan shown lowers risk as far as the model allows.
        </div>
      )}
      <div className="overflow-x-auto">
        <table className="min-w-full text-sm">
          <thead><tr className="text-left text-xs text-ink-2 border-b border-line">
            <th className="py-1.5 pr-3 font-medium">Action</th><th className="pr-3 font-medium text-right">Current</th>
            <th className="pr-3 font-medium text-right">Proposed</th><th className="pr-3 font-medium text-right">Change</th>
            <th className="font-medium text-right">Effort</th></tr></thead>
          <tbody>
            {r.actions.map((x) => (
              <tr key={x.feature} className="border-b border-line/70">
                <td className="py-1.5 pr-3">{x.direction === "increase" ? "Raise" : "Reduce"} {x.label.toLowerCase()}</td>
                <td className="pr-3 text-right tabular-nums">{x.current}</td>
                <td className="pr-3 text-right tabular-nums font-medium">{x.proposed}</td>
                <td className="pr-3 text-right tabular-nums">{x.change > 0 ? "+" : ""}{Number(x.change.toFixed(1))}</td>
                <td className="text-right tabular-nums">{x.effort.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-3 text-sm">
        Model-estimated risk <b>{pct(r.original_risk)}</b> → <b>{pct(r.new_risk)}</b>
        {r.valid ? <span className="text-emerald-700"> (below threshold {num(r.threshold, 3)})</span>
          : <span className="text-red-700"> (still above threshold)</span>}
        <span className="text-ink-2"> · total effort {r.effort.toFixed(2)} · margin {r.margin ?? 0}</span>
      </div>
      {rules && (
        <div className="mt-4 border-t border-line pt-3">
          <div className="text-xs font-medium text-ink-2 mb-1">Would the previous rule-based advice clear the threshold?</div>
          <div className="text-xs text-ink-2 mb-2">Rules fired: {rules.fired_rules.length ? rules.fired_rules.map((f) => f.advice).join("; ") : "none"}</div>
          <div className="grid sm:grid-cols-2 gap-2 text-sm">
            {["rule_minimum", "rule_full"].map((k) => (
              <div key={k} className="rounded-lg border border-line px-3 py-2">
                <div className="text-xs text-ink-2">{k === "rule_minimum" ? "Rules, minimum compliance" : "Rules, backlog fully cleared"}</div>
                <div>Risk {pct(rules[k].new_risk)} · effort {rules[k].effort.toFixed(2)} ·{" "}
                  <span className={rules[k].clears_threshold ? "text-emerald-700" : "text-red-700"}>
                    {rules[k].clears_threshold ? "clears" : "does not clear"}</span></div>
              </div>
            ))}
          </div>
        </div>
      )}
      <Note>Effort is the MAD-scaled L1 change (each unit ≈ one typical spread of that field across the benchmark records).
        Risks are estimates of a model trained on a synthetic benchmark: lowering the estimated risk is not evidence that a real delay is avoided.</Note>
    </Card>
  );
}

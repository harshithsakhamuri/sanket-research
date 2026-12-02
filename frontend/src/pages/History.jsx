import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, fmtDate, pct } from "../api";
import { PageTitle } from "../components/Layout";
import { Button, Card, ConformalBadge, ErrorBox, Loading, Table, TierBadge, useApi } from "../components/ui";

const PAGE = 25;

export default function History() {
  const nav = useNavigate();
  const [params] = useSearchParams();
  const batch = params.get("batch");
  const [page, setPage] = useState(0);
  const [tier, setTier] = useState("");
  const [flagged, setFlagged] = useState("");
  const [q, setQ] = useState("");
  const qs = new URLSearchParams({ limit: PAGE, offset: page * PAGE });
  if (tier) qs.set("tier", tier);
  if (flagged) qs.set("flagged", flagged);
  if (q) qs.set("q", q);
  if (batch) qs.set("batch_id", batch);
  const d = useApi(() => api.get(`/predictions?${qs}`), [page, tier, flagged, q, batch]);
  return (
    <div className="space-y-4">
      <PageTitle title="Prediction history" subtitle={batch ? `Batch #${batch} rows` : "Every assessment, with the model version that produced it"} />
      <Card>
        <div className="flex flex-wrap gap-2 mb-3">
          <input className="field w-48" placeholder="Search project id" value={q} onChange={(e) => { setPage(0); setQ(e.target.value); }} aria-label="Search project id" />
          <select className="field w-36" value={tier} onChange={(e) => { setPage(0); setTier(e.target.value); }} aria-label="Tier filter">
            <option value="">All tiers</option>{["Low", "Medium", "High", "Critical"].map((t) => <option key={t}>{t}</option>)}
          </select>
          <select className="field w-36" value={flagged} onChange={(e) => { setPage(0); setFlagged(e.target.value); }} aria-label="Flag filter">
            <option value="">Flagged & not</option><option value="true">Flagged</option><option value="false">Not flagged</option>
          </select>
        </div>
        {d.error && <ErrorBox error={d.error} />}
        {d.loading && !d.data ? <Loading /> : d.data && (
          <>
            <Table rows={d.data.items} onRowClick={(r) => nav(`/history/${r.id}`)} columns={[
              { key: "id", label: "#" }, { key: "created_at", label: "When", render: (r) => fmtDate(r.created_at) },
              { key: "project_id", label: "Project" }, { key: "district", label: "District" }, { key: "current_stage", label: "Stage" },
              { key: "probability", label: "Risk", align: "right", render: (r) => pct(r.probability) },
              { key: "risk_tier", label: "Tier", render: (r) => <TierBadge tier={r.risk_tier} /> },
              { key: "conformal_label", label: "Conformal", render: (r) => <ConformalBadge label={r.conformal_label} /> },
              { key: "model_version", label: "Model", render: (r) => `v${r.model_version}` },
              { key: "batch_id", label: "Batch", render: (r) => r.batch_id ?? "—" },
              { key: "outcome", label: "Outcome", render: (r) => r.outcome ?? "—" },
            ]} empty="No assessments match." />
            <div className="flex items-center justify-between mt-3 text-sm text-ink-2">
              <span>{d.data.total} total</span>
              <div className="flex gap-2">
                <Button variant="secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</Button>
                <Button variant="secondary" disabled={(page + 1) * PAGE >= d.data.total} onClick={() => setPage(page + 1)}>Next</Button>
              </div>
            </div>
          </>
        )}
      </Card>
    </div>
  );
}

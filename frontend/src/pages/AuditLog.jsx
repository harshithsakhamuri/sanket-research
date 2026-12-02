import { useState } from "react";
import { api, fmtDate } from "../api";
import { PageTitle } from "../components/Layout";
import { Button, Card, ErrorBox, Loading, Table, useApi } from "../components/ui";

const PAGE = 50;

export default function AuditLog() {
  const [page, setPage] = useState(0);
  const [action, setAction] = useState("");
  const qs = new URLSearchParams({ limit: PAGE, offset: page * PAGE });
  if (action) qs.set("action", action);
  const d = useApi(() => api.get(`/audit?${qs}`), [page, action]);
  return (
    <div className="space-y-4">
      <PageTitle title="Audit log" subtitle="Logins, predictions, batches, outcomes, model versions and settings changes" />
      <Card>
        <select className="field w-56 mb-3" value={action} onChange={(e) => { setPage(0); setAction(e.target.value); }} aria-label="Action filter">
          <option value="">All actions</option>
          {["login", "login_failed", "prediction", "batch_scored", "outcome_recorded", "retrain_requested", "model_activated",
            "settings_updated", "user_created", "user_updated", "report_downloaded", "batch_downloaded", "password_changed"].map((a) => <option key={a}>{a}</option>)}
        </select>
        {d.error && <ErrorBox error={d.error} />}
        {d.loading && !d.data ? <Loading /> : d.data && (
          <>
            <Table rows={d.data.items} columns={[
              { key: "ts", label: "Time", render: (r) => fmtDate(r.ts) }, { key: "username", label: "User" },
              { key: "action", label: "Action" }, { key: "entity", label: "Entity", render: (r) => `${r.entity}${r.entity_id ? ` #${r.entity_id}` : ""}` },
              { key: "details", label: "Details", render: (r) => <code className="text-[11px]">{JSON.stringify(r.details)}</code> },
            ]} />
            <div className="flex justify-between items-center mt-3 text-sm text-ink-2">
              <span>{d.data.total} events</span>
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

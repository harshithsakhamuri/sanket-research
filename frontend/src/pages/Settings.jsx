import { useEffect, useState } from "react";
import { api, fmtDate } from "../api";
import { useAuth } from "../auth";
import { PageTitle } from "../components/Layout";
import { Button, Card, ErrorBox, Loading, Note, Table, useApi } from "../components/ui";

export default function Settings() {
  const { can } = useAuth();
  return (
    <div className="space-y-4">
      <PageTitle title="Settings" />
      <Defaults editable={can("admin")} />
      <Password />
      {can("admin") && <Users />}
    </div>
  );
}

function Defaults({ editable }) {
  const d = useApi(() => api.get("/settings"));
  const [v, setV] = useState(null);
  const [msg, setMsg] = useState(null);
  const [err, setErr] = useState(null);
  useEffect(() => { if (d.data) setV(d.data); }, [d.data]);
  if (!v) return d.error ? <ErrorBox error={d.error} /> : <Loading />;
  const save = async () => {
    try {
      setErr(null);
      setV(await api.put("/settings", { default_cost_ratio: Number(v.default_cost_ratio), default_capacity: Number(v.default_capacity), safety_margin: Number(v.safety_margin) }));
      setMsg("Saved.");
    } catch (e) { setErr(e); }
  };
  return (
    <Card title="Decision defaults" subtitle={editable ? "Used when an officer does not override them" : "Read-only (admin can edit)"}>
      <div className="grid sm:grid-cols-3 gap-3">
        <div><label className="label" htmlFor="cr">Cost ratio (missed delay : false alarm)</label>
          <input id="cr" type="number" step="0.25" min="0.25" className="field" disabled={!editable} value={v.default_cost_ratio} onChange={(e) => setV({ ...v, default_cost_ratio: e.target.value })} /></div>
        <div><label className="label" htmlFor="cp">Officer capacity N (fix-first)</label>
          <input id="cp" type="number" min="1" className="field" disabled={!editable} value={v.default_capacity} onChange={(e) => setV({ ...v, default_capacity: e.target.value })} /></div>
        <div><label className="label" htmlFor="sm">Safety margin below threshold</label>
          <input id="sm" type="number" step="0.005" min="0" max="0.5" className="field" disabled={!editable} value={v.safety_margin} onChange={(e) => setV({ ...v, safety_margin: e.target.value })} /></div>
      </div>
      {editable && <div className="mt-3 flex items-center gap-3"><Button onClick={save}>Save</Button>{msg && <span className="text-xs text-emerald-700">{msg}</span>}</div>}
      <ErrorBox error={err} />
      <Note>The decision threshold for any cost ratio is re-tuned on the validation split of the active model. A safety margin asks the advice to reach a risk below threshold − margin, trading effort for robustness.</Note>
      <Note>Data origin note (backend/config/app_config.json): {v.data_origin_note ? v.data_origin_note : <em>empty</em>}</Note>
    </Card>
  );
}

function Password() {
  const [cur, setCur] = useState("");
  const [nw, setNw] = useState("");
  const [msg, setMsg] = useState(null);
  const [err, setErr] = useState(null);
  const save = async (e) => {
    e.preventDefault();
    try { setErr(null); await api.post("/auth/change-password", { current_password: cur, new_password: nw }); setMsg("Password changed."); setCur(""); setNw(""); }
    catch (e2) { setErr(e2); }
  };
  return (
    <Card title="Change password">
      <form onSubmit={save} className="flex flex-wrap items-end gap-2">
        <div><label className="label" htmlFor="cur">Current</label><input id="cur" type="password" className="field" value={cur} onChange={(e) => setCur(e.target.value)} autoComplete="current-password" /></div>
        <div><label className="label" htmlFor="nw">New (min 8)</label><input id="nw" type="password" className="field" value={nw} onChange={(e) => setNw(e.target.value)} autoComplete="new-password" /></div>
        <Button type="submit">Change</Button>{msg && <span className="text-xs text-emerald-700">{msg}</span>}
      </form>
      <ErrorBox error={err} />
    </Card>
  );
}

function Users() {
  const d = useApi(() => api.get("/users"));
  const [f, setF] = useState({ username: "", password: "", full_name: "", role: "officer" });
  const [err, setErr] = useState(null);
  const create = async (e) => {
    e.preventDefault();
    try { setErr(null); await api.post("/users", f); setF({ username: "", password: "", full_name: "", role: "officer" }); d.reload(); }
    catch (e2) { setErr(e2); }
  };
  const patch = async (u, body) => { try { await api.patch(`/users/${u.id}`, body); d.reload(); } catch (e2) { setErr(e2); } };
  return (
    <Card title="Users" subtitle="admin: everything · officer: predict, batch, outcomes · viewer: read-only">
      <ErrorBox error={err} />
      {d.data && <Table rows={d.data} columns={[
        { key: "username", label: "Username" }, { key: "full_name", label: "Name" },
        { key: "role", label: "Role", render: (u) => (
          <select className="field w-28 py-0.5" value={u.role} onChange={(e) => patch(u, { role: e.target.value })} aria-label={`Role of ${u.username}`}>
            {["admin", "officer", "viewer"].map((r) => <option key={r}>{r}</option>)}</select>) },
        { key: "is_active", label: "Active", render: (u) => (
          <button className="text-brand-600 text-xs hover:underline" onClick={() => patch(u, { is_active: !u.is_active })}>{u.is_active ? "Active (deactivate)" : "Inactive (activate)"}</button>) },
        { key: "created_at", label: "Created", render: (u) => fmtDate(u.created_at) },
      ]} />}
      <form onSubmit={create} className="flex flex-wrap items-end gap-2 mt-4">
        <div><label className="label" htmlFor="nu">Username</label><input id="nu" className="field" value={f.username} onChange={(e) => setF({ ...f, username: e.target.value })} /></div>
        <div><label className="label" htmlFor="nn">Full name</label><input id="nn" className="field" value={f.full_name} onChange={(e) => setF({ ...f, full_name: e.target.value })} /></div>
        <div><label className="label" htmlFor="np">Password</label><input id="np" type="password" className="field" value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} autoComplete="new-password" /></div>
        <div><label className="label" htmlFor="nr">Role</label><select id="nr" className="field" value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })}>
          {["admin", "officer", "viewer"].map((r) => <option key={r}>{r}</option>)}</select></div>
        <Button type="submit">Add user</Button>
      </form>
    </Card>
  );
}

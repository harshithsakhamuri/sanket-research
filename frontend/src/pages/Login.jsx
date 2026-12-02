import { useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../auth";
import { Contours, Icon, LogoMark, Wordmark } from "../components/brand";

const PILLARS = [
  { icon: "check", title: "Tested advice", text: "Every recommended action is checked: does it actually lower the model-estimated risk below the threshold?" },
  { icon: "gauge", title: "Uncertainty-aware", text: "Calibrated probabilities and 90% conformal sets: delay, no delay or honestly uncertain." },
  { icon: "route", title: "Fix first", text: "Rank flagged projects by risk reduction per unit of effort, within officer capacity." },
];

const ROLES = [
  { id: "officer", label: "Officer", hint: "Assess projects, upload batches, record outcomes" },
  { id: "viewer", label: "Viewer", hint: "Read-only dashboards and analytics" },
  { id: "admin", label: "Admin", hint: "Models, users, settings and audit log" },
];

export default function Login() {
  const { login } = useAuth();
  const nav = useNavigate();
  const loc = useLocation();
  const [role, setRole] = useState("officer");
  const [u, setU] = useState("");
  const [p, setP] = useState("");
  const [show, setShow] = useState(false);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    fetch("/api/health").then((r) => r.json()).then(setHealth).catch(() => setHealth({ status: "down" }));
  }, []);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true); setErr(null);
    try { await login(u.trim(), p); nav(loc.state?.from || "/", { replace: true }); }
    catch (e2) { setErr(e2.status === 401 ? "Incorrect username or password." : e2.message || "Sign-in failed."); }
    finally { setBusy(false); }
  };

  const online = health?.status === "ok";

  return (
    <div className="min-h-screen grid lg:grid-cols-[1.08fr_1fr] bg-surface">
      {/* Brand panel */}
      <aside className="relative hidden lg:flex flex-col justify-between overflow-hidden bg-brand-900 text-white px-12 py-10">
        <Contours className="absolute inset-0 w-full h-full" />
        <div className="absolute -right-24 -bottom-24 h-80 w-80 rounded-full bg-gold-500/10 blur-3xl" aria-hidden />
        <div className="relative"><Wordmark light /></div>

        <div className="relative max-w-xl">
          <p className="eyebrow !text-gold-400">Gujarat · land acquisition</p>
          <h1 className="font-display text-[44px] leading-[1.08] font-semibold mt-3">
            See delays coming.<br />
            <span className="text-gold-400">Fix what matters first.</span>
          </h1>
          <p className="mt-4 text-brand-100/80 text-[15px] leading-relaxed max-w-md">
            Delay-risk prediction for land acquisition projects, with advice that is tested, uncertainty-aware and prioritised for limited officer capacity.
          </p>
          <ul className="mt-8 space-y-4">
            {PILLARS.map((x) => (
              <li key={x.title} className="flex gap-3.5">
                <span className="mt-0.5 grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-white/10 text-gold-400 ring-1 ring-white/10">
                  <Icon name={x.icon} className="w-[18px] h-[18px]" />
                </span>
                <div>
                  <div className="font-semibold">{x.title}</div>
                  <div className="text-sm text-brand-100/70 leading-snug">{x.text}</div>
                </div>
              </li>
            ))}
          </ul>
        </div>

        <div className="relative flex flex-wrap items-center gap-x-6 gap-y-2 text-xs text-brand-100/70">
          <span className="inline-flex items-center gap-2">
            <span className={`h-2 w-2 rounded-full ${online ? "bg-emerald-400" : health ? "bg-red-400" : "bg-white/40"}`} />
            {online ? "System online" : health ? "API unreachable" : "Checking system…"}
          </span>
          {online && <span>Model v{health.model_version} active</span>}
          {online && <span className="font-mono">dataset {health.data_sha256.slice(0, 10)}…</span>}
        </div>
      </aside>

      {/* Form panel */}
      <main className="flex items-center justify-center px-5 py-10 sm:px-10">
        <div className="w-full max-w-[420px] rise">
          <div className="lg:hidden mb-8 flex justify-center"><Wordmark /></div>
          <div className="mb-7">
            <p className="eyebrow">Secure sign-in</p>
            <h2 className="font-display text-3xl font-semibold text-brand-900 mt-1.5">Welcome back</h2>
            <p className="text-sm text-ink-2 mt-1.5">Sign in with the account issued by your administrator.</p>
          </div>

          <div className="grid grid-cols-3 gap-1.5 rounded-2xl bg-white p-1.5 ring-1 ring-line mb-2" role="tablist" aria-label="Account type">
            {ROLES.map((r) => (
              <button key={r.id} type="button" role="tab" aria-selected={role === r.id}
                onClick={() => { setRole(r.id); if (!u || ROLES.some((x) => x.id === u)) setU(r.id); }}
                className={`rounded-xl py-2 text-sm font-semibold transition ${role === r.id ? "bg-brand-800 text-white shadow-lift" : "text-ink-2 hover:bg-surface"}`}>
                {r.label}
              </button>
            ))}
          </div>
          <p className="text-xs text-ink-3 mb-6 min-h-[16px]">{ROLES.find((r) => r.id === role).hint}</p>

          <form onSubmit={submit} className="space-y-4" noValidate>
            {err && (
              <div role="alert" className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-800">
                <Icon name="close" className="w-4 h-4 mt-0.5 shrink-0" /> {err}
              </div>
            )}
            <div>
              <label className="label" htmlFor="u">Username</label>
              <div className="relative">
                <Icon name="user" className="w-[18px] h-[18px] absolute left-3 top-1/2 -translate-y-1/2 text-ink-3" />
                <input id="u" className="field !pl-10 !py-2.5" value={u} onChange={(e) => setU(e.target.value)}
                  autoComplete="username" placeholder="e.g. officer" required autoFocus />
              </div>
            </div>
            <div>
              <label className="label" htmlFor="p">Password</label>
              <div className="relative">
                <Icon name="lock" className="w-[18px] h-[18px] absolute left-3 top-1/2 -translate-y-1/2 text-ink-3" />
                <input id="p" type={show ? "text" : "password"} className="field !pl-10 !pr-10 !py-2.5" value={p}
                  onChange={(e) => setP(e.target.value)} autoComplete="current-password" placeholder="Enter your password" required />
                <button type="button" onClick={() => setShow(!show)} aria-label={show ? "Hide password" : "Show password"}
                  className="absolute right-2 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-ink-3 hover:text-ink hover:bg-surface">
                  <Icon name={show ? "eyeOff" : "eye"} className="w-[18px] h-[18px]" />
                </button>
              </div>
            </div>
            <button type="submit" disabled={busy || !u || !p}
              className="group w-full inline-flex items-center justify-center gap-2 rounded-xl bg-brand-800 px-4 py-3 text-sm font-semibold text-white shadow-lift transition hover:bg-brand-900 disabled:bg-brand-300 disabled:shadow-none">
              {busy ? "Signing in…" : "Sign in"}
              {!busy && <Icon name="arrow" className="w-4 h-4 transition group-hover:translate-x-0.5" />}
            </button>
          </form>

          <div className="mt-8 flex items-center gap-3 rounded-2xl bg-white px-4 py-3 ring-1 ring-line">
            <LogoMark size={28} />
            <p className="text-xs text-ink-2 leading-snug">
              Role-based access with signed session tokens. Every sign-in, prediction and model change is recorded in the audit log.
            </p>
          </div>
          <p className="mt-6 text-center text-[11px] text-ink-3">
            Risks and advice are model estimates trained on a synthetic benchmark, not guarantees.
          </p>
        </div>
      </main>
    </div>
  );
}

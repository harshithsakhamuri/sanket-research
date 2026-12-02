import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { useAuth } from "../auth";
import { Contours, Icon, Wordmark } from "./brand";

const ALL = ["admin", "officer", "viewer"];
const W = ["admin", "officer"];
const SECTIONS = [
  { title: "Operate", items: [
    { to: "/", label: "Dashboard", icon: "dashboard", roles: ALL },
    { to: "/predict", label: "Predict & advise", icon: "target", roles: W },
    { to: "/batch", label: "Batch upload", icon: "upload", roles: W },
    { to: "/history", label: "Prediction history", icon: "history", roles: ALL },
  ] },
  { title: "Insight", items: [
    { to: "/analytics", label: "Analytics", icon: "chart", roles: ALL },
    { to: "/data", label: "Data check", icon: "database", roles: ALL },
    { to: "/evidence", label: "Research evidence", icon: "flask", roles: ALL },
  ] },
  { title: "Govern", items: [
    { to: "/models", label: "Models", icon: "layers", roles: ALL },
    { to: "/audit", label: "Audit log", icon: "shield", roles: ["admin"] },
    { to: "/settings", label: "Settings", icon: "settings", roles: ALL },
  ] },
];
const ROLE_CHIP = { admin: "bg-gold-500/20 text-gold-300", officer: "bg-emerald-400/15 text-emerald-200", viewer: "bg-white/10 text-brand-100" };

function Sidebar({ onNavigate }) {
  const { user, logout } = useAuth();
  const initials = (user.full_name || user.username).split(/\s+/).map((s) => s[0]).join("").slice(0, 2).toUpperCase();
  return (
    <div className="relative flex h-full flex-col overflow-hidden bg-brand-900 text-brand-100">
      <Contours className="absolute inset-0 h-full w-full opacity-60" stroke="rgba(230,187,100,0.10)" grid="rgba(255,255,255,0.025)" />
      <div className="relative px-5 pt-6 pb-5"><Wordmark light /></div>
      <nav className="relative flex-1 overflow-y-auto px-3 pb-4">
        {SECTIONS.map((s) => {
          const items = s.items.filter((i) => i.roles.includes(user.role));
          if (!items.length) return null;
          return (
            <div key={s.title} className="mt-4 first:mt-1">
              <div className="px-3 pb-1.5 text-[10.5px] font-bold uppercase tracking-[0.16em] text-brand-300/70">{s.title}</div>
              {items.map((n) => (
                <NavLink key={n.to} to={n.to} end={n.to === "/"} onClick={onNavigate}
                  className={({ isActive }) => `group relative my-0.5 flex items-center gap-3 rounded-xl px-3 py-2 text-[13.5px] font-medium transition ${
                    isActive ? "bg-white/10 text-white" : "text-brand-100/75 hover:bg-white/5 hover:text-white"}`}>
                  {({ isActive }) => (
                    <>
                      {isActive && <span className="absolute left-0 top-1/2 h-5 w-1 -translate-y-1/2 rounded-r-full bg-gold-500" />}
                      <Icon name={n.icon} className={`w-[18px] h-[18px] ${isActive ? "text-gold-400" : "text-brand-300 group-hover:text-brand-100"}`} />
                      {n.label}
                    </>
                  )}
                </NavLink>
              ))}
            </div>
          );
        })}
      </nav>
      <div className="relative m-3 rounded-2xl bg-white/[0.06] p-3 ring-1 ring-white/10">
        <div className="flex items-center gap-3">
          <div className="grid h-9 w-9 place-items-center rounded-xl bg-gold-500 text-sm font-bold text-brand-950">{initials}</div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-semibold text-white">{user.full_name || user.username}</div>
            <span className={`mt-0.5 inline-block rounded-md px-1.5 py-px text-[10.5px] font-bold uppercase tracking-wider ${ROLE_CHIP[user.role]}`}>{user.role}</span>
          </div>
          <button onClick={logout} title="Sign out" aria-label="Sign out"
            className="rounded-lg p-2 text-brand-200 hover:bg-white/10 hover:text-white">
            <Icon name="logout" className="w-[18px] h-[18px]" />
          </button>
        </div>
      </div>
    </div>
  );
}

export default function Layout() {
  const [open, setOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const loc = useLocation();
  useEffect(() => { fetch("/api/health").then((r) => r.json()).then(setHealth).catch(() => setHealth(null)); }, [loc.pathname]);
  useEffect(() => { setOpen(false); }, [loc.pathname]);
  const today = new Date().toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: "numeric" });

  return (
    <div className="min-h-screen bg-surface lg:pl-64">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 lg:block"><Sidebar /></aside>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <button className="absolute inset-0 bg-brand-950/50" aria-label="Close navigation" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-72 shadow-2xl"><Sidebar onNavigate={() => setOpen(false)} /></aside>
        </div>
      )}
      <header className="sticky top-0 z-20 border-b border-line/80 bg-surface/85 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-7xl items-center gap-3 px-4 sm:px-6">
          <button className="rounded-lg p-2 text-ink-2 hover:bg-white lg:hidden" onClick={() => setOpen(true)} aria-label="Open navigation">
            <Icon name="menu" />
          </button>
          <div className="lg:hidden"><span className="font-display text-lg font-semibold text-brand-900">SANKET</span></div>
          <div className="ml-auto flex items-center gap-2 text-xs">
            <span className="hidden sm:inline text-ink-3">{today}</span>
            {health && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-2.5 py-1 font-semibold text-ink-2 ring-1 ring-line">
                <span className={`h-1.5 w-1.5 rounded-full ${health.model_loaded ? "bg-emerald-500" : "bg-red-500"}`} />
                {health.model_loaded ? `Model v${health.model_version} live` : "No active model"}
              </span>
            )}
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 rise" key={loc.pathname}>
        <Outlet />
      </main>
    </div>
  );
}

export function PageTitle({ title, subtitle, eyebrow, children }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div>
        {eyebrow && <p className="eyebrow mb-1">{eyebrow}</p>}
        <h1 className="font-display text-[26px] font-semibold leading-tight text-brand-900">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-ink-2">{subtitle}</p>}
      </div>
      {children}
    </div>
  );
}

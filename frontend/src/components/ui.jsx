import { useEffect, useState } from "react";
import { Icon } from "./brand";

export function Card({ title, subtitle, actions, children, className = "" }) {
  return (
    <section className={`bg-white border border-line/70 rounded-2xl shadow-card p-4 sm:p-5 ${className}`}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-2 mb-3">
          <div>
            {title && <h2 className="text-[15px] font-bold text-brand-900 tracking-tight">{title}</h2>}
            {subtitle && <p className="text-xs text-ink-2 mt-0.5">{subtitle}</p>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint, icon, accent = "brand" }) {
  const tone = accent === "gold" ? "bg-gold-100 text-gold-700" : "bg-brand-50 text-brand-700";
  return (
    <div className="relative overflow-hidden bg-white border border-line/70 rounded-2xl shadow-card px-4 py-3.5">
      <div className="flex items-start justify-between gap-2">
        <div className="text-xs font-semibold text-ink-2">{label}</div>
        {icon && <span className={`grid h-8 w-8 place-items-center rounded-xl ${tone}`}><Icon name={icon} className="w-4 h-4" /></span>}
      </div>
      <div className="font-display text-[26px] font-semibold text-brand-900 mt-1 tabular-nums leading-none">{value}</div>
      {hint && <div className="text-[11px] text-ink-3 mt-1.5">{hint}</div>}
    </div>
  );
}

const TIER = {
  Low: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  Medium: "bg-amber-50 text-amber-800 ring-amber-200",
  High: "bg-orange-50 text-orange-800 ring-orange-200",
  Critical: "bg-red-50 text-red-800 ring-red-200",
};
const TIER_ICON = { Low: "▽", Medium: "◇", High: "△", Critical: "▲" };

export function TierBadge({ tier }) {
  return (
    <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ring-1 ${TIER[tier] || "bg-slate-100"}`}>
      <span aria-hidden>{TIER_ICON[tier]}</span>{tier}
    </span>
  );
}

const CONF = {
  delay: ["bg-red-50 text-red-800 ring-red-200", "Delay"],
  "no delay": ["bg-emerald-50 text-emerald-800 ring-emerald-200", "No delay"],
  uncertain: ["bg-slate-100 text-slate-700 ring-slate-300", "Uncertain"],
};
export function ConformalBadge({ label }) {
  const [cls, text] = CONF[label] || CONF.uncertain;
  return <span className={`inline-flex rounded-full px-2 py-0.5 text-xs font-medium ring-1 ${cls}`}>{text}</span>;
}

const STAB = {
  stable: ["bg-emerald-50 text-emerald-800 ring-emerald-200", "✓ Stable advice"],
  moderate: ["bg-amber-50 text-amber-800 ring-amber-200", "~ Moderately stable"],
  fragile: ["bg-red-50 text-red-800 ring-red-200", "! Fragile advice"],
};
export function StabilityBadge({ stability }) {
  if (!stability || !stability.badge) return null;
  const [cls, text] = STAB[stability.badge];
  return (
    <span title={`Plan stays below threshold under ${stability.n_valid}/${stability.n_models} bootstrap retrains`}
      className={`inline-flex rounded-full px-2 py-0.5 text-xs font-medium ring-1 ${cls}`}>
      {text} ({stability.n_valid}/{stability.n_models})
    </span>
  );
}

export function ErrorBox({ error }) {
  if (!error) return null;
  const details = Array.isArray(error.details) ? error.details : null;
  return (
    <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
      <strong>{error.message || String(error)}</strong>
      {details && (
        <ul className="list-disc ml-5 mt-1 text-xs">
          {details.map((d, i) => <li key={i}>{d.field ? `${d.field}: ` : ""}{d.message}</li>)}
        </ul>
      )}
    </div>
  );
}

export function Loading({ text = "Loading…" }) {
  return (<div className="flex items-center justify-center gap-2 py-8 text-sm text-ink-2"><span className="h-4 w-4 animate-spin rounded-full border-2 border-brand-200 border-t-brand-700" />{text}</div>);
}

export function Button({ variant = "primary", className = "", ...props }) {
  const v = {
    primary: "bg-brand-800 text-white shadow-sm hover:bg-brand-900 disabled:bg-brand-200 disabled:shadow-none",
    secondary: "bg-white text-brand-900 border border-line hover:border-brand-300 hover:bg-brand-50 disabled:opacity-50",
    danger: "bg-red-600 text-white hover:bg-red-700 disabled:bg-slate-300",
  }[variant];
  return <button className={`rounded-xl px-3.5 py-2 text-sm font-semibold transition ${v} ${className}`} {...props} />;
}

export function useApi(fn, deps = []) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let alive = true;
    setState((s) => ({ ...s, loading: true }));
    fn().then((data) => alive && setState({ data, error: null, loading: false }))
      .catch((error) => alive && setState({ data: null, error, loading: false }));
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);
  return { ...state, reload: () => setTick((t) => t + 1) };
}

export function Table({ columns, rows, empty = "No rows", onRowClick }) {
  return (
    <div className="overflow-x-auto -mx-1">
      <table className="min-w-full text-sm">
        <thead>
          <tr className="text-left text-[11px] uppercase tracking-wider text-ink-3 border-b border-line">
            {columns.map((c) => <th key={c.key} className={`px-2 py-2.5 font-semibold whitespace-nowrap ${c.align === "right" ? "text-right" : ""}`}>{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 && <tr><td colSpan={columns.length} className="px-2 py-6 text-center text-ink-3">{empty}</td></tr>}
          {rows.map((r, i) => (
            <tr key={r.id ?? i} onClick={onRowClick ? () => onRowClick(r) : undefined}
              className={`border-b border-line/60 last:border-0 ${onRowClick ? "cursor-pointer hover:bg-brand-50/60" : ""}`}>
              {columns.map((c) => (
                <td key={c.key} className={`px-2 py-1.5 whitespace-nowrap ${c.align === "right" ? "text-right tabular-nums" : ""}`}>
                  {c.render ? c.render(r) : r[c.key]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export const Note = ({ children }) => <p className="text-[11px] text-ink-3 mt-2 leading-snug">{children}</p>;

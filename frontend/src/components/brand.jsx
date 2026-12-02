// Brand mark, topographic contour art and a small stroke-icon set.

export function LogoMark({ size = 36, className = "" }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" className={className} aria-hidden>
      <rect width="64" height="64" rx="16" fill="#0f4535" />
      <path d="M32 9l19 7.5v13.5c0 11.6-8 20.6-19 25-11-4.4-19-13.4-19-25V16.5z" fill="#155a45" stroke="#d9a441" strokeWidth="3" strokeLinejoin="round" />
      <path d="M21 29.5h22M21 37.5h22M32 21v26" stroke="#e6bb64" strokeWidth="2.6" strokeLinecap="round" />
      <circle cx="32" cy="33.5" r="3.2" fill="#f8ecd2" />
    </svg>
  );
}

export function Wordmark({ light = false }) {
  return (
    <div className="flex items-center gap-3">
      <LogoMark />
      <div className="leading-tight">
        <div className={`font-display text-[19px] font-semibold tracking-tight ${light ? "text-white" : "text-brand-900"}`}>
          SANKET
        </div>
        <div className={`text-[10.5px] font-semibold uppercase tracking-[0.16em] ${light ? "text-brand-200/80" : "text-ink-3"}`}>
          Land acquisition intelligence
        </div>
      </div>
    </div>
  );
}

/** Concentric, slightly irregular contour rings plus a faint parcel grid. */
export function Contours({ className = "", stroke = "rgba(230,187,100,0.22)", grid = "rgba(255,255,255,0.05)" }) {
  const centers = [[520, 160, 15], [130, 470, 11], [600, 560, 8]];
  return (
    <svg className={className} viewBox="0 0 720 640" preserveAspectRatio="xMidYMid slice" aria-hidden>
      <defs>
        <pattern id="parcels" width="48" height="48" patternUnits="userSpaceOnUse">
          <path d="M48 0H0V48" fill="none" stroke={grid} strokeWidth="1" />
        </pattern>
      </defs>
      <rect width="720" height="640" fill="url(#parcels)" />
      {centers.map(([cx, cy, n], k) =>
        Array.from({ length: n }, (_, i) => {
          const r = 22 + i * 26;
          const wob = 0.18 + (i % 3) * 0.04;
          const d = Array.from({ length: 48 }, (_, j) => {
            const a = (j / 48) * Math.PI * 2;
            const rr = r * (1 + wob * Math.sin(a * 3 + i * 0.7 + k));
            return `${(cx + rr * Math.cos(a) * 1.25).toFixed(1)},${(cy + rr * Math.sin(a)).toFixed(1)}`;
          });
          return <polygon key={`${k}-${i}`} points={d.join(" ")} fill="none" stroke={stroke}
            strokeWidth={i % 4 === 0 ? 1.6 : 1} strokeLinejoin="round" style={{ filter: "none" }} />;
        }),
      )}
    </svg>
  );
}

const P = {
  dashboard: "M3 13h8V3H3zm10 8h8V11h-8zM3 21h8v-6H3zm10-18v6h8V3z",
  target: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zm0-4a5 5 0 1 0 0-10 5 5 0 0 0 0 10zm0-4a1 1 0 1 0 0-2 1 1 0 0 0 0 2z",
  history: "M3 12a9 9 0 1 0 3-6.7M3 4v4h4M12 7v5l3 2",
  upload: "M12 16V4m0 0L7 9m5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3",
  chart: "M4 20V10m6 10V4m6 16v-7m4 7H2",
  database: "M12 3c4.4 0 8 1.3 8 3s-3.6 3-8 3-8-1.3-8-3 3.6-3 8-3zm8 3v12c0 1.7-3.6 3-8 3s-8-1.3-8-3V6m16 6c0 1.7-3.6 3-8 3s-8-1.3-8-3",
  layers: "M12 3 2 8l10 5 10-5zM2 13l10 5 10-5M2 18l10 5 10-5",
  flask: "M9 3h6M10 3v6L4 19a1.5 1.5 0 0 0 1.3 2h13.4a1.5 1.5 0 0 0 1.3-2L14 9V3M7 15h10",
  shield: "M12 3 4 6v6c0 5 3.4 8.4 8 9.9 4.6-1.5 8-4.9 8-9.9V6z M9 12l2 2 4-4",
  settings: "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6zm7.4-3a7.4 7.4 0 0 0-.1-1.3l2-1.6-2-3.4-2.4 1a7.6 7.6 0 0 0-2.2-1.3L14.3 3h-4l-.4 2.5a7.6 7.6 0 0 0-2.2 1.3l-2.4-1-2 3.4 2 1.6a7.4 7.4 0 0 0 0 2.6l-2 1.6 2 3.4 2.4-1a7.6 7.6 0 0 0 2.2 1.3l.4 2.5h4l.4-2.5a7.6 7.6 0 0 0 2.2-1.3l2.4 1 2-3.4-2-1.6c.1-.4.1-.9.1-1.3z",
  logout: "M15 4h3a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-3M10 17l5-5-5-5M15 12H3",
  menu: "M4 6h16M4 12h16M4 18h16",
  close: "M6 6l12 12M18 6 6 18",
  eye: "M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12zm10 3a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  eyeOff: "M3 3l18 18M10.6 5.1A10 10 0 0 1 12 5c6.4 0 10 7 10 7a17 17 0 0 1-3.3 4.2M6.6 6.6A17 17 0 0 0 2 12s3.6 7 10 7a9.7 9.7 0 0 0 5.4-1.6M9.9 9.9a3 3 0 0 0 4.2 4.2",
  check: "M5 12.5l4.5 4.5L19 7.5",
  spark: "M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6",
  lock: "M6 11h12v10H6zM8 11V7a4 4 0 0 1 8 0v4",
  user: "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8zm-7 9a7 7 0 0 1 14 0",
  gauge: "M12 14l4-4M3.5 17a9 9 0 1 1 17 0",
  scale: "M12 3v18M5 7h14M7 7l-3 7a3 3 0 0 0 6 0zm10 0-3 7a3 3 0 0 0 6 0zM8 21h8",
  route: "M6 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4zm12-10a2 2 0 1 0 0-4 2 2 0 0 0 0 4zM6 15V9a4 4 0 0 1 4-4h6M18 9v6a4 4 0 0 1-4 4H8",
  arrow: "M5 12h14M13 6l6 6-6 6",
};

export function Icon({ name, className = "w-5 h-5", strokeWidth = 1.8 }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor" strokeWidth={strokeWidth}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={P[name]} />
    </svg>
  );
}

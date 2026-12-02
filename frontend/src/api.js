// Thin fetch wrapper: JWT from localStorage, consistent error envelope.
const TOKEN_KEY = "bg_token";

export function getToken() {
  try { return localStorage.getItem(TOKEN_KEY); } catch { return null; }
}
export function setToken(t) {
  try { t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY); } catch { /* ignore */ }
}

export class ApiError extends Error {
  constructor(status, code, message, details) {
    super(message);
    this.status = status; this.code = code; this.details = details;
  }
}

async function request(path, { method = "GET", body, form, raw } = {}) {
  const headers = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let payload;
  if (form) payload = form;
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  const res = await fetch(`/api${path}`, { method, headers, body: payload });
  if (!res.ok) {
    let err = { code: `http_${res.status}`, message: res.statusText, details: null };
    try { const j = await res.json(); if (j.error) err = j.error; } catch { /* non-JSON */ }
    if (res.status === 401 && path !== "/auth/login") { setToken(null); window.dispatchEvent(new Event("bg-logout")); }
    throw new ApiError(res.status, err.code, err.message, err.details);
  }
  if (raw) return res;
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? res.json() : res.text();
}

export const api = {
  get: (p) => request(p),
  post: (p, body) => request(p, { method: "POST", body }),
  put: (p, body) => request(p, { method: "PUT", body }),
  patch: (p, body) => request(p, { method: "PATCH", body }),
  upload: (p, form) => request(p, { method: "POST", form }),
  async login(username, password) {
    const form = new URLSearchParams({ username, password });
    const res = await fetch("/api/auth/login", {
      method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, body: form,
    });
    const j = await res.json().catch(() => ({}));
    if (!res.ok) throw new ApiError(res.status, j.error?.code, j.error?.message || "Login failed", j.error?.details);
    return j;
  },
  async download(p, fallbackName) {
    const res = await request(p, { raw: true });
    const blob = await res.blob();
    const cd = res.headers.get("content-disposition") || "";
    const name = (cd.match(/filename="?([^"]+)"?/) || [])[1] || fallbackName;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  },
  async imageUrl(p) {
    const res = await request(p, { raw: true });
    return URL.createObjectURL(await res.blob());
  },
};

export const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(d)}%`);
export const num = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
export const fmtDate = (s) => (s ? new Date(s).toLocaleString() : "—");

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, getToken, setToken } from "./api";

const AuthCtx = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [ready, setReady] = useState(false);

  const refresh = useCallback(async () => {
    if (!getToken()) { setUser(null); setReady(true); return; }
    try { setUser(await api.get("/auth/me")); } catch { setUser(null); } finally { setReady(true); }
  }, []);

  useEffect(() => {
    refresh();
    const onLogout = () => setUser(null);
    window.addEventListener("bg-logout", onLogout);
    return () => window.removeEventListener("bg-logout", onLogout);
  }, [refresh]);

  const login = async (username, password) => {
    const t = await api.login(username, password);
    setToken(t.access_token);
    await refresh();
  };
  const logout = () => { setToken(null); setUser(null); };
  const can = (...roles) => !!user && roles.includes(user.role);

  return <AuthCtx.Provider value={{ user, ready, login, logout, can }}>{children}</AuthCtx.Provider>;
}

export const useAuth = () => useContext(AuthCtx);

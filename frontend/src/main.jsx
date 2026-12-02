import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import "leaflet/dist/leaflet.css";
import "./index.css";
import { AuthProvider, useAuth } from "./auth";
import Layout from "./components/Layout";
import { Loading } from "./components/ui";
import Login from "./pages/Login";
import Dashboard from "./pages/Dashboard";
import Predict from "./pages/Predict";
import History from "./pages/History";
import PredictionDetail from "./pages/PredictionDetail";
import Batch from "./pages/Batch";
import Analytics from "./pages/Analytics";
import DataCheck from "./pages/DataCheck";
import Models from "./pages/Models";
import Evidence from "./pages/Evidence";
import AuditLog from "./pages/AuditLog";
import Settings from "./pages/Settings";

function Guard({ roles, children }) {
  const { user, ready } = useAuth();
  const loc = useLocation();
  if (!ready) return <Loading />;
  if (!user) return <Navigate to="/login" replace state={{ from: loc.pathname }} />;
  if (roles && !roles.includes(user.role)) return <Navigate to="/" replace />;
  return children;
}

function App() {
  const { user, ready } = useAuth();
  return (
    <Routes>
      <Route path="/login" element={ready && user ? <Navigate to="/" replace /> : <Login />} />
      <Route element={<Guard><Layout /></Guard>}>
        <Route index element={<Dashboard />} />
        <Route path="predict" element={<Guard roles={["admin", "officer"]}><Predict /></Guard>} />
        <Route path="history" element={<History />} />
        <Route path="history/:id" element={<PredictionDetail />} />
        <Route path="batch" element={<Guard roles={["admin", "officer"]}><Batch /></Guard>} />
        <Route path="analytics" element={<Analytics />} />
        <Route path="data" element={<DataCheck />} />
        <Route path="models" element={<Models />} />
        <Route path="evidence" element={<Evidence />} />
        <Route path="audit" element={<Guard roles={["admin"]}><AuditLog /></Guard>} />
        <Route path="settings" element={<Settings />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <BrowserRouter>
      <AuthProvider>
        <App />
      </AuthProvider>
    </BrowserRouter>
  </React.StrictMode>,
);

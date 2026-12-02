"""API: auth, roles, validation envelope, every endpoint group, retrain + rollback."""
import io

import pytest
from fastapi.testclient import TestClient

from bhoomiguard import config as C


@pytest.fixture(scope="module")
def client():
    from app.cli import main as cli
    from app.main import app
    with TestClient(app) as c:  # runs start-up: tables + seeded users
        cli(["train", "--no-feedback"])  # v1 (fast override model for tests)
        yield c


def tok(client, user, pw):
    r = client.post("/api/auth/login", data={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="module")
def H(client):
    return {"admin": tok(client, "admin", "admin-pass-123"), "officer": tok(client, "officer", "officer-pass-123"),
            "viewer": tok(client, "viewer", "viewer-pass-123")}


@pytest.fixture(scope="module")
def project(df):
    row = df.iloc[3]
    body = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in C.FEATURES if k not in C.DERIVED}
    body["project_id"] = "TEST-API-1"
    return body


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_login_failure_uses_error_envelope(client):
    r = client.post("/api/auth/login", data={"username": "admin", "password": "wrong"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_credentials"


def test_requires_auth(client):
    r = client.get("/api/dashboard")
    assert r.status_code == 401 and r.json()["error"]["code"] == "not_authenticated"
    r = client.get("/api/dashboard", headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 401


def test_me_roles(client, H):
    for role in ("admin", "officer", "viewer"):
        assert client.get("/api/auth/me", headers=H[role]).json()["role"] == role


def test_viewer_cannot_predict_or_upload(client, H, project):
    assert client.post("/api/predict", json=project, headers=H["viewer"]).status_code == 403
    r = client.post("/api/batch", files={"file": ("a.csv", b"x\n1\n", "text/csv")}, headers=H["viewer"])
    assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"


def test_officer_cannot_admin(client, H):
    assert client.post("/api/models/retrain", json={}, headers=H["officer"]).status_code == 403
    assert client.get("/api/audit", headers=H["officer"]).status_code == 403
    assert client.put("/api/settings", json={"default_capacity": 5}, headers=H["officer"]).status_code == 403
    assert client.get("/api/users", headers=H["officer"]).status_code == 403


def test_validation_errors(client, H, project):
    bad = {**project, "acquired_land_parcels": project["total_land_parcels"] + 1}
    r = client.post("/api/predict", json=bad, headers=H["officer"])
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    r = client.post("/api/predict", json={**project, "district": "Atlantis"}, headers=H["officer"])
    assert r.status_code == 422
    r = client.post("/api/predict", json={**project, "survey_completed_percent": 140}, headers=H["officer"])
    assert r.status_code == 422


def test_predict_full_assessment(client, H, project):
    r = client.post("/api/predict", json={**project, "cost_ratio": 2.0}, headers=H["officer"])
    assert r.status_code == 200, r.text
    a = r.json()
    assert 0 <= a["probability"] <= 1
    assert a["risk_tier"] in {"Low", "Medium", "High", "Critical"}
    assert a["conformal"]["label"] in {"delay", "no delay", "uncertain"}
    assert a["flagged"] == (a["probability"] >= a["threshold"])
    assert a["input"]["pending_land_parcels"] == project["total_land_parcels"] - project["acquired_land_parcels"]
    assert "model-estimated" in a["disclaimer"]
    rec = a["recourse"]
    if a["flagged"]:
        for f in C.IMMUTABLE:
            assert rec["counterfactual"][f] == a["input"][f]
        assert {"rule_minimum", "rule_full", "fired_rules"} <= set(a["rule_advice"])
        assert a["stability"]["n_models"] == 3
    pid = a["id"]
    assert client.get(f"/api/predictions/{pid}", headers=H["viewer"]).status_code == 200
    pdf = client.get(f"/api/predictions/{pid}/report.pdf", headers=H["viewer"])
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf" and pdf.content[:4] == b"%PDF"
    r = client.post(f"/api/predictions/{pid}/outcome", json={"outcome": "Yes"}, headers=H["viewer"])
    assert r.status_code == 403
    r = client.post(f"/api/predictions/{pid}/outcome", json={"outcome": "Yes", "notes": "t"}, headers=H["officer"])
    assert r.status_code == 200 and r.json()["outcome"] == "Yes"


def test_whatif_and_schema(client, H, project):
    s = client.get("/api/schema", headers=H["viewer"]).json()
    assert set(s["actionable"]) == set(C.ACTIONABLE)
    r = client.post("/api/predict/whatif", json=project, headers=H["officer"])
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1


def test_history_listing(client, H):
    r = client.get("/api/predictions?limit=5", headers=H["viewer"])
    assert r.status_code == 200 and r.json()["total"] >= 1


def test_batch_upload_validation_drift_and_download(client, H, df):
    sub = df.iloc[100:160].copy()
    sub.loc[sub.index[0], "acquired_land_parcels"] = sub.loc[sub.index[0], "total_land_parcels"] + 5  # must be rejected
    buf = io.StringIO()
    sub.drop(columns=[C.TARGET]).to_csv(buf, index=False)
    r = client.post("/api/batch", files={"file": ("real_rows.csv", buf.getvalue().encode(), "text/csv")},
                    headers=H["officer"])
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["n_rows"] == 60 and b["n_invalid"] == 1 and b["n_valid"] == 59
    assert b["validation"]["row_errors"][0]["row"] == 2
    assert "max_psi" in b["drift"]
    b2 = client.get(f"/api/batches/{b['id']}", headers=H["viewer"]).json()
    assert b2["advice_status"] == "complete"
    d = client.get(f"/api/batches/{b['id']}/download", headers=H["viewer"])
    assert d.status_code == 200 and "delay_probability" in d.text.splitlines()[0]
    assert client.get("/api/drift", headers=H["viewer"]).status_code == 200
    r = client.post("/api/batch", files={"file": ("x.csv", b"district\nSurat\n", "text/csv")}, headers=H["officer"])
    assert r.status_code == 422 and r.json()["error"]["code"] == "missing_columns"


def test_prioritise_respects_capacity(client, H):
    r = client.post("/api/prioritise", json={"capacity": 3}, headers=H["viewer"])
    assert r.status_code == 200
    j = r.json()
    assert j["fix_first"]["n_selected"] <= 3 and j["risk_only"]["n_selected"] <= 3
    r = client.post("/api/prioritise", json={"capacity": 50, "effort_budget": 1.0}, headers=H["viewer"])
    assert r.json()["fix_first"]["effort_used"] <= 1.0 + 1e-9


def test_dashboard_analytics_datacheck(client, H):
    assert client.get("/api/dashboard", headers=H["viewer"]).status_code == 200
    r = client.get("/api/analytics/rates", headers=H["viewer"]).json()
    assert len(r["district"]["rows"]) == 20 and "message" in r["district"]
    assert all(row["ci_low"] <= row["rate"] <= row["ci_high"] for row in r["district"]["rows"])
    d = client.get("/api/data/check", headers=H["viewer"]).json()
    assert d["n_rows"] == 10_000 and "Synthetic benchmark" in d["data_origin_note"]
    assert client.get("/api/analytics/delay-by?field=district", headers=H["viewer"]).status_code == 200
    assert client.get("/api/analytics/delay-by?field=legal_cases", headers=H["viewer"]).status_code == 422
    for path in ("/api/analytics/bottlenecks", "/api/research/summary"):
        assert client.get(path, headers=H["viewer"]).status_code in (200, 404)


def test_research_official(client, H):
    r = client.get("/api/research/official", headers=H["viewer"])
    assert client.get("/api/research/official").status_code == 401
    if r.status_code == 404:
        pytest.skip("MoSPI studies not run")
    assert r.status_code == 200
    d = r.json()
    assert set(d["table_results"]["columns"]) == {"june2024", "oct2026", "oct2026_nyd"}
    assert all(c["sources"] for row in d["table_sources"]["rows"] for c in row["cells"].values())
    for study, names in d["figures"].items():
        for n in names[:1]:
            f = client.get(f"/api/research/official/figures/{study}/{n}", headers=H["viewer"])
            assert f.status_code == 200 and f.headers["content-type"] == "image/png"
    for bad in ("oct2026/..%2F..%2Fsummary", "nope/reliability", "oct2026/tables"):
        assert client.get(f"/api/research/official/figures/{bad}", headers=H["viewer"]).status_code == 404


def test_models_cards_settings_audit(client, H):
    models = client.get("/api/models", headers=H["viewer"]).json()
    v = models[0]["version"]
    det = client.get(f"/api/models/{v}", headers=H["viewer"]).json()
    assert set(det["confusion_matrix"]) == {"tp", "fp", "tn", "fn"}
    card = client.get(f"/api/models/{v}/card.json", headers=H["viewer"]).json()
    assert card["data"]["sha256"] and card["conformal"]["alpha"] == 0.1
    assert "Model card" in client.get(f"/api/models/{v}/card.md", headers=H["viewer"]).text
    r = client.put("/api/settings", json={"safety_margin": 0.02}, headers=H["admin"])
    assert r.status_code == 200 and r.json()["safety_margin"] == 0.02
    a = client.get("/api/audit?limit=200", headers=H["admin"]).json()
    actions = {i["action"] for i in a["items"]}
    assert {"login", "prediction", "batch_scored", "outcome_recorded", "settings_updated"} <= actions


def test_user_management(client, H):
    r = client.post("/api/users", json={"username": "officer2", "password": "pw-long-enough", "role": "officer"},
                    headers=H["admin"])
    assert r.status_code == 201
    assert client.post("/api/users", json={"username": "officer2", "password": "pw-long-enough", "role": "officer"},
                       headers=H["admin"]).status_code == 409
    tok(client, "officer2", "pw-long-enough")


def test_retrain_with_feedback_and_rollback(client, H):
    r = client.post("/api/models/retrain", json={"include_feedback": True, "activate": True}, headers=H["admin"])
    assert r.status_code == 202
    job = client.get(f"/api/models/jobs/{r.json()['job_id']}", headers=H["admin"]).json()
    assert job["status"] == "done", job
    versions = client.get("/api/models", headers=H["viewer"]).json()
    assert versions[0]["version"] == job["version"] and versions[0]["is_active"]
    old = versions[-1]["version"]
    r = client.post(f"/api/models/{old}/activate", headers=H["admin"])
    assert r.status_code == 200 and r.json()["is_active"]
    assert client.get("/api/health").json()["model_version"] == old

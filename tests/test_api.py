"""Comprehensive tests for all FastAPI REST endpoints."""

from fastapi.testclient import TestClient

from backend.api import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "LeadIntel AI"
    assert "version" in body


def test_settings_never_exposes_raw_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value-1234567890")
    resp = client.get("/api/settings")
    assert resp.status_code == 200
    assert "sk-super-secret-value-1234567890" not in resp.text
    assert resp.json()["openai_configured"] is True
    assert resp.json()["openai_key_preview"].startswith("sk-")


def test_validate_endpoint_blocks_ssrf_and_preserves_w_domains():
    resp = client.post(
        "/api/validate",
        json={
            "domains": ["postman.com", "webflow.com", "www.wise.com", "localhost", "192.168.0.1", "file:///etc/passwd"],
            "verify_dns": False,
        },
    )
    assert resp.status_code == 200
    results = {r["input"]: r for r in resp.json()["results"]}
    assert results["postman.com"]["is_valid"] is True
    assert results["webflow.com"]["normalized_domain"] == "webflow.com"
    assert results["www.wise.com"]["normalized_domain"] == "wise.com"
    assert results["localhost"]["is_valid"] is False
    assert results["192.168.0.1"]["is_valid"] is False
    assert results["file:///etc/passwd"]["is_valid"] is False


def test_companies_leadership_analytics_and_exports():
    comp_resp = client.get("/api/companies?latest_only=true")
    assert comp_resp.status_code == 200
    data = comp_resp.json()
    assert data["count"] == len(data["companies"])

    comp_all = client.get("/api/companies?latest_only=false")
    assert comp_all.status_code == 200

    if data["count"] > 0:
        first_domain = data["companies"][0]["domain"]
        detail = client.get(f"/api/companies/{first_domain}")
        assert detail.status_code == 200
        assert detail.json()["domain"] == first_domain

    not_found = client.get("/api/companies/definitely-not-in-db-xyz.example")
    assert not_found.status_code == 404

    lead_resp = client.get("/api/leadership")
    assert lead_resp.status_code == 200
    assert "leadership" in lead_resp.json()

    ana_resp = client.get("/api/analytics")
    assert ana_resp.status_code == 200
    assert "unique_domains" in ana_resp.json()
    assert "token_savings_pct" in ana_resp.json()

    exp_json = client.get("/api/export/json")
    assert exp_json.status_code == 200
    assert "application/json" in exp_json.headers["content-type"]

    exp_csv = client.get("/api/export/csv")
    assert exp_csv.status_code == 200
    assert "text/csv" in exp_csv.headers["content-type"]


def test_runs_and_404_handling():
    runs_resp = client.get("/api/runs?limit=10")
    assert runs_resp.status_code == 200
    runs = runs_resp.json()["runs"]
    if runs:
        run_id = runs[0]["run_id"]
        detail = client.get(f"/api/runs/{run_id}")
        assert detail.status_code == 200
        assert detail.json()["run"]["run_id"] == run_id

    assert client.get("/api/runs/nonexistent_run_id_999").status_code == 404
    assert client.delete("/api/runs/nonexistent_run_id_999").status_code == 404


def test_extract_request_validation_errors():
    # Empty domains list -> 422
    assert client.post("/api/extract", json={"domains": []}).status_code == 422
    # Out-of-range max_pages -> 422
    assert client.post("/api/extract", json={"domains": ["postman.com"], "max_pages": 99}).status_code == 422

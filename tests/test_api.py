from fastapi.testclient import TestClient

from wealthpilot.api import app, baseline_verdict

client = TestClient(app)


def test_health_reports_baseline_mode(monkeypatch):
    monkeypatch.delenv("WEALTHPILOT_PROVIDER", raising=False)
    assert client.get("/health").json() == {"status": "ok", "mode": "deterministic_baseline"}


def test_index_page_served():
    r = client.get("/")
    assert r.status_code == 200 and "WealthPilot" in r.text


def test_baseline_verdict_rules():
    assert baseline_verdict([]) == "approve"
    assert baseline_verdict(["Revenue declined 3% year-over-year"]) == "review"
    assert baseline_verdict(["DSCR 0.7 is below 1.0 — cannot cover debt service"]) == "decline"
    assert baseline_verdict(["Altman Z'-score 0.9 is in the distress zone (below 1.23)"]) == "decline"


def test_case_pauses_then_human_decides(monkeypatch):
    monkeypatch.delenv("WEALTHPILOT_PROVIDER", raising=False)
    r = client.post("/api/cases", json={"profile": "healthy"})
    assert r.status_code == 200
    body = r.json()
    assert body["awaiting_human_decision"] is True
    assert body["final_status"] is None
    assert body["recommended_verdict"] in {"approve", "review", "decline"}
    d = client.post(f"/api/cases/{body['case_id']}/decision", json={"approved": True, "notes": "ok"})
    assert d.status_code == 200
    assert d.json()["final_status"] == body["recommended_verdict"]
    again = client.post(f"/api/cases/{body['case_id']}/decision", json={"approved": True})
    assert again.status_code == 409


def test_overleveraged_case_cites_policy_and_can_be_sent_back(monkeypatch):
    monkeypatch.delenv("WEALTHPILOT_PROVIDER", raising=False)
    body = client.post("/api/cases", json={"profile": "overleveraged"}).json()
    assert body["red_flags"]
    assert all({"source", "clause", "text"} <= set(p) for p in body["policy_findings"])
    d = client.post(f"/api/cases/{body['case_id']}/decision", json={"approved": False})
    assert d.json()["final_status"] == "sent_back"


def test_override_requires_approval_and_bad_input_rejected():
    body = client.post("/api/cases", json={"profile": "illiquid"}).json()
    r = client.post(
        f"/api/cases/{body['case_id']}/decision",
        json={"approved": False, "override_verdict": "approve"},
    )
    assert r.status_code == 422
    assert client.post("/api/cases", json={}).status_code == 422
    assert client.post("/api/cases", json={"profile": "healthy", "statement": None, "x": 1}).status_code == 422
    assert client.post("/api/cases/nope/decision", json={"approved": True}).status_code == 404


def test_custom_statement_with_nonfinite_value_rejected():
    stmt = {
        "company_id": "X", "period": "P", "revenue": "NaN", "prior_period_revenue": 1, "cogs": 1,
        "operating_expenses": 1, "ebit": 1, "interest_expense": 1, "net_income": 1,
        "total_assets": 1, "current_assets": 1, "current_liabilities": 1, "total_liabilities": 1,
        "shareholder_equity": 1, "retained_earnings": 1, "total_debt_service": 1,
    }
    assert client.post("/api/cases", json={"statement": stmt}).status_code == 422

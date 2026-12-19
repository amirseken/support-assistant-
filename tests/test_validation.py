from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_empty_message_is_rejected():
    r = client.post("/chat", json={"thread_id": "t", "message": ""})
    assert r.status_code == 422


def test_missing_thread_id_is_rejected():
    r = client.post("/chat", json={"message": "hi"})
    assert r.status_code == 422


def test_bad_decision_is_rejected():
    r = client.post("/resume", json={"thread_id": "t", "decision": "maybe"})
    assert r.status_code == 422


def test_resume_with_nothing_pending_returns_409():
    r = client.post("/resume", json={"thread_id": "nothing-here", "decision": "approve"})
    assert r.status_code == 409
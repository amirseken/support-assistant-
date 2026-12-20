from fastapi.testclient import TestClient

from app import main
from app.main import app

client = TestClient(app)


def test_per_ip_limit_returns_429(monkeypatch):
    main._hits.clear()
    monkeypatch.setattr(main, "PER_IP_LIMIT", 2)
    # empty messages are rejected with 422, but they still count toward the limit
    codes = [client.post("/chat", json={"message": "", "thread_id": "t"}).status_code
             for _ in range(3)]
    assert codes == [422, 422, 429]


def test_health_is_never_limited(monkeypatch):
    main._hits.clear()
    monkeypatch.setattr(main, "PER_IP_LIMIT", 1)
    for _ in range(5):
        assert client.get("/health").status_code == 200


def test_message_too_long_is_rejected():
    main._hits.clear()
    r = client.post("/chat", json={"message": "x" * 501, "thread_id": "t"})
    assert r.status_code == 422
# test_health.py
# Tests the /health endpoint of the backend.
# It exists to prove the app starts and answers requests.

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_returns_ok():
    """GET /health should return 200 and {"status": "ok"}."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unknown_route_returns_404():
    """An unknown path should return 404, not crash the server."""
    response = client.get("/does-not-exist")
    assert response.status_code == 404


def test_health_rejects_post():
    """/health only allows GET, so POST should return 405."""
    response = client.post("/health")
    assert response.status_code == 405

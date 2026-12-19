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


def test_bare_address_redirects_to_the_home_page():
    """Opening http://host:8000/ should lead to the home page, not a 404."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307) and response.headers["location"] == "/app/index.html"
    assert client.get("/").status_code == 200

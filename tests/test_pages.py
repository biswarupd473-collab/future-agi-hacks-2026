# test_pages.py
# Checks that every front end page is served and calls only API routes that exist.
# It exists because the HTML/JS is not covered by other tests, and a typo in a route would only
# show up in the browser.

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
PAGES = ["index.html", "intake.html", "brief.html", "interview.html", "dashboard.html", "candidate.html", "audit.html", "reviews.html", "policy.html", "fairness.html", "calibration.html", "outcomes.html", "common.js"]


@pytest.mark.parametrize("name", PAGES)
def test_page_is_served(name):
    response = TestClient(app).get(f"/app/{name}")
    assert response.status_code == 200 and len(response.text) > 100


def route_paths() -> list[re.Pattern]:
    """Every route of the app as a regex, with {param} turned into a wildcard."""
    # The OpenAPI schema lists every API path, including those from included routers.
    return [re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + "$") for path in app.openapi()["paths"]]


@pytest.mark.parametrize("name", [p for p in PAGES if p.endswith(".html")])
def test_pages_call_only_existing_api_routes(name):
    source = (FRONTEND / name).read_text(encoding="utf-8")
    calls = set(re.findall(r"[`\"'](/(?:employer|interview|report|decision|message|calibration)/[^`\"'?]*)", source))
    patterns = route_paths()
    for call in calls:
        if call.endswith("/${path}"):
            continue  # interview.html builds this URL from a name; checked in the next test
        # JavaScript template pieces such as ${roleId} stand for ids.
        concrete = re.sub(r"\$\{[^}]+\}", "1", call).rstrip("/")
        assert any(p.match(concrete) for p in patterns), f"{name} calls {call} but no such route exists"


def test_interview_page_posts_only_to_existing_candidate_routes():
    source = (FRONTEND / "interview.html").read_text(encoding="utf-8")
    names = set(re.findall(r"post\(\"([\w-]+)\"", source))
    assert names == {"consent", "answer", "resume", "delete", "voluntary", "background-check", "ask"}
    for name in names:
        assert any(p.match(f"/interview/token/{name}") for p in route_paths()), name


def test_pages_never_use_innerhtml_with_data():
    """Untrusted text (answers, extracted text, quotes) must be shown with textContent, not innerHTML."""
    for name in PAGES:
        source = (FRONTEND / name).read_text(encoding="utf-8")
        for line in source.splitlines():
            if "innerHTML" in line and not line.strip().startswith("//"):
                # The only allowed use builds a fixed template from constants (intake.html weights row).
                assert name == "intake.html" and "data-key" in line, f"{name}: {line.strip()}"


def test_every_page_loads_the_shared_stylesheet_and_has_no_inline_styles():
    assert TestClient(app).get("/app/style.css").status_code == 200
    for name in [p for p in PAGES if p.endswith(".html")]:
        source = (FRONTEND / name).read_text(encoding="utf-8")
        assert '<link rel="stylesheet" href="/app/style.css">' in source, name
        assert "<style>" not in source, f"{name} still has an inline style block"


def test_intake_page_has_weight_buttons_total_bar_and_custom_attribute_button():
    """The intake page needs -10/+10 buttons, a 100-point total bar and the + button for custom attributes."""
    source = (FRONTEND / "intake.html").read_text(encoding="utf-8")
    for needle in ('"minus10"', '"plus10"', 'id="total-progress"', "TOTAL_POINTS = 100", 'id="add-attr"', "custom_fields"):
        assert needle in source, needle


def test_intake_page_quality_keys_match_the_backend():
    """The form must offer exactly the candidate qualities the server accepts (clear_need is not asked)."""
    from backend.qualities import CANDIDATE_QUALITIES
    source = (FRONTEND / "intake.html").read_text(encoding="utf-8")
    block = source.split("const QUALITIES = {", 1)[1].split("};", 1)[0]
    keys = re.findall(r"(\w+):\s*\"", block)
    assert sorted(keys) == sorted(CANDIDATE_QUALITIES)

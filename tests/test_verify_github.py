# test_verify_github.py
# Tests GitHub verification: link parsing, the API reads (with a fake transport, no network), claim labels,
# the feature flag, the employer-only routes, and that nothing here can reach or change a score.
# It exists because verification must stay optional, safe against odd links, and separate from scoring.
import json

import httpx
import pytest

from backend import consent, routes_interview, routes_report, scoring, verify_github
from backend.llm import LLMError
from db.database import get_row, insert_row, list_rows
from tests.test_consent import client, conn, token  # noqa: F401
from tests.test_scoring import ANSWER, check, ids, item  # noqa: F401
from tests.test_scoring import cid as scoring_cid  # noqa: F401

NOW = verify_github.datetime(2026, 1, 1, tzinfo=verify_github.timezone.utc)
REPOS = [
    {"name": "club-site", "language": "Python", "fork": False, "pushed_at": "2025-12-30T00:00:00Z"},
    {"name": "forked-lib", "language": "Rust", "fork": True, "pushed_at": "2025-12-29T00:00:00Z"},
    {"name": "poster-tool", "language": "JavaScript", "fork": False, "pushed_at": "2025-12-01T00:00:00Z"},
    {"name": "notes", "language": "Python", "fork": False, "pushed_at": "2025-11-01T00:00:00Z"},
]


def fake_github(repos=REPOS, repo_status=200, commits_status=200, seen=None):
    """An httpx client whose "GitHub" answers from the data above and records every request."""
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        path = request.url.path
        if path.endswith("/repos") and path.startswith("/users/"):
            return httpx.Response(repo_status, json=repos if repo_status == 200 else {})
        if path.endswith("/commits"):
            return httpx.Response(commits_status, json=[{"sha": "a"}, {"sha": "b"}] if commits_status == 200 else {})
        if path.endswith("/contents/"):
            name = path.split("/")[3]
            files = [{"name": "README.md"}, {"name": "tests"}] if name == "club-site" else [{"name": "main.py"}]
            return httpx.Response(200, json=files)
        return httpx.Response(404, json={})
    return httpx.Client(transport=httpx.MockTransport(handler))


def candidate_with(conn, url="https://github.com/octocat", resume="I build sites in Python and React."):
    role = insert_row(conn, "roles", {"title": "R"})
    return insert_row(conn, "candidates", {"role_id": role, "status": "scored", "github_url": url,
                                           "redacted_text": resume})


def fake_skills(monkeypatch, *skills):
    monkeypatch.setattr(verify_github, "call_llm_json", lambda *a, **k: verify_github.ClaimedSkills(
        skills=[verify_github.ClaimedSkill(skill=s, quote=q) for s, q in skills]))


# ---- link parsing ----
@pytest.mark.parametrize("url,expected", [
    ("https://github.com/octocat", "octocat"), ("http://www.github.com/octo-cat/", "octo-cat"),
    ("github.com/octocat/hello-world", "octocat"), ("  https://GitHub.com/Octocat?tab=repos ", "Octocat")])
def test_valid_links_give_the_user_name(url, expected):
    assert verify_github.parse_username(url) == expected


@pytest.mark.parametrize("url", [
    "", "octocat", "https://gitlab.com/octocat", "https://evil.com/github.com/octocat",
    "https://github.com.evil.com/octocat", "https://github.com/-bad", "https://github.com/a--b",
    "https://github.com/../etc/passwd", "https://github.com/" + "a" * 40, "javascript:alert(1)", "https://github.com/"])
def test_other_links_are_refused(url):
    assert verify_github.parse_username(url) is None


def test_flag_values(monkeypatch):
    monkeypatch.delenv("ENABLE_VERIFICATION", raising=False)
    assert verify_github.enabled() is False
    for on in ("1", "true", "YES", "on"):
        monkeypatch.setenv("ENABLE_VERIFICATION", on)
        assert verify_github.enabled() is True
    monkeypatch.setenv("ENABLE_VERIFICATION", "0")
    assert verify_github.enabled() is False


# ---- reading GitHub ----
def test_profile_reads_languages_commits_tests_and_readme_and_skips_forks():
    seen = []
    profile = verify_github.fetch_profile(fake_github(seen=seen), "octocat", now=NOW)
    assert profile["languages"] == {"Python": 2, "JavaScript": 1}      # the Rust fork is not counted
    assert profile["repos_checked"] == 3 and profile["recent_commits"] == 6
    assert profile["repos_with_tests"] == 1 and profile["repos_with_readme"] == 1
    assert {r["name"] for r in profile["repos"]} == {"club-site", "poster-tool", "notes"}
    assert all(r.url.host == "api.github.com" for r in seen) and len(seen) <= 1 + 2 * verify_github.MAX_REPOS_CHECKED


def test_token_is_sent_only_when_set(monkeypatch):
    seen = []
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    verify_github.fetch_profile(fake_github(seen=seen), "octocat", now=NOW)
    assert "authorization" not in seen[0].headers
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    seen.clear()
    verify_github.fetch_profile(fake_github(seen=seen), "octocat", now=NOW)
    assert seen[0].headers["authorization"] == "Bearer secret-token"


@pytest.mark.parametrize("repos,status,kind", [([], 200, "no_profile"), ([], 404, "no_profile"),
                                                (REPOS, 403, "rate_limited"), (REPOS, 429, "rate_limited"),
                                                (REPOS, 500, "error")])
def test_github_problems_have_a_kind(repos, status, kind):
    client = fake_github(repos=repos, repo_status=status)
    with pytest.raises(verify_github.GitHubProblem) as problem:
        verify_github.fetch_profile(client, "octocat", now=NOW)
    assert problem.value.kind == kind


def test_forks_only_counts_as_no_profile():
    with pytest.raises(verify_github.GitHubProblem) as problem:
        verify_github.fetch_profile(fake_github(repos=[REPOS[1]]), "octocat", now=NOW)
    assert problem.value.kind == "no_profile"


def test_empty_repository_does_not_stop_the_check():
    profile = verify_github.fetch_profile(fake_github(commits_status=409), "octocat", now=NOW)
    assert profile["recent_commits"] == 0 and profile["repos_checked"] == 3


def test_network_failure_is_a_problem_not_a_crash():
    def broken(request):
        raise httpx.ConnectError("offline")
    client = httpx.Client(transport=httpx.MockTransport(broken))
    with pytest.raises(verify_github.GitHubProblem) as problem:
        verify_github.fetch_profile(client, "octocat", now=NOW)
    assert problem.value.kind == "error"


# ---- claimed skills and labels ----
def test_claimed_skills_keep_only_real_quotes(monkeypatch):
    resume = "I build sites in Python and React."
    fake_skills(monkeypatch, ("Python", "build sites in Python"), ("Kubernetes", "ran large Kubernetes clusters"),
                ("python", "Python and React"), ("React", "React"))
    kept = verify_github.extract_claimed_skills(resume)
    assert [k["skill"] for k in kept] == ["Python", "React"]       # invented quote and duplicate dropped


def test_claimed_skills_need_a_resume_and_pass_only_the_resume(monkeypatch):
    seen = []
    monkeypatch.setattr(verify_github, "call_llm_json", lambda s, messages, schema, **k: (
        seen.append(messages[0]["content"]), verify_github.ClaimedSkills())[1])
    assert verify_github.extract_claimed_skills("   ") == [] and seen == []
    verify_github.extract_claimed_skills("I use Python")
    assert json.loads(seen[0]) == {"resume": "I use Python"}


def test_labels_verified_unverified_and_claimed():
    profile = {"languages": {"Python": 2, "JavaScript": 1, "C++": 1}}
    claims = [{"skill": "Python 3", "quote": "q"}, {"skill": "JS", "quote": "q"}, {"skill": "Figma", "quote": "q"},
              {"skill": "Django", "quote": "q"}, {"skill": "C", "quote": "q"}, {"skill": "C++", "quote": "q"}]
    labels = {c["skill"]: c["label"] for c in verify_github.label_claims(claims, profile)}
    assert labels == {"Python 3": "verified", "JS": "verified", "Figma": "unverified",
                      "Django": "unverified", "C": "unverified", "C++": "verified"}
    assert {c["label"] for c in verify_github.label_claims(claims, None)} == {"claimed"}


def test_unverified_text_does_not_accuse():
    text = verify_github.label_claims([{"skill": "Figma", "quote": "q"}], {"languages": {}})[0]["evidence"]
    assert "not seen" in text.lower() and "false" in text.lower()


# ---- storing a check ----
def test_check_is_stored_and_replaced_on_rerun(conn, monkeypatch):
    fake_skills(monkeypatch, ("Python", "sites in Python"), ("React", "and React"))
    cid = candidate_with(conn)
    result = verify_github.verify_candidate(conn, cid, client=fake_github())
    assert result["status"] == "ok" and {c["skill"]: c["label"] for c in result["claims"]} == {
        "Python": "verified", "React": "unverified"}
    verify_github.verify_candidate(conn, cid, client=fake_github())
    assert len(list_rows(conn, "verifications")) == 1


def test_github_failure_is_stored_as_status_and_claims_stay_claimed(conn, monkeypatch):
    fake_skills(monkeypatch, ("Python", "sites in Python"))
    cid = candidate_with(conn)
    result = verify_github.verify_candidate(conn, cid, client=fake_github(repo_status=403))
    assert result["status"] == "rate_limited" and result["summary"] is None
    assert result["claims"][0]["label"] == "claimed"


def test_no_link_is_stored_as_no_link(conn, monkeypatch):
    fake_skills(monkeypatch, ("Python", "sites in Python"))
    cid = candidate_with(conn, url=None)
    assert verify_github.verify_candidate(conn, cid)["status"] == "no_link"


def test_llm_failure_still_stores_the_github_facts(conn, monkeypatch):
    def broken(*a, **k):
        raise LLMError("down")
    monkeypatch.setattr(verify_github, "call_llm_json", broken)
    result = verify_github.verify_candidate(conn, candidate_with(conn), client=fake_github())
    assert result["status"] == "ok" and result["claims"] == [] and result["summary"]["recent_commits"] > 0


def test_get_verification_is_none_before_a_check(conn):
    assert verify_github.get_verification(conn, candidate_with(conn)) is None


def test_deleting_the_candidate_deletes_the_check(conn, monkeypatch):
    fake_skills(monkeypatch)
    cid = candidate_with(conn)
    verify_github.verify_candidate(conn, cid, client=fake_github())
    conn.execute("DELETE FROM candidates WHERE id = ?", (cid,))
    assert list_rows(conn, "verifications") == []


# ---- blind scoring stays intact ----
def test_scorer_never_sees_the_github_link_and_scores_do_not_change(conn, scoring_cid, monkeypatch):
    sent = []

    def fake(system, messages, schema, **kw):
        sent.append(json.dumps(messages))
        if schema is scoring.ScoreResult:
            return scoring.ScoreResult(scores=[item(conn, scoring_cid)])
        return scoring.CheckResult(checks=[check()])
    monkeypatch.setattr(scoring, "call_llm_json", fake)
    plain = [(r["quality"], r["score"]) for r in scoring.score_candidate(conn, scoring_cid)]
    conn.execute("UPDATE candidates SET github_url = 'https://github.com/octocat' WHERE id = ?", (scoring_cid,))
    insert_row(conn, "verifications", {"candidate_id": scoring_cid, "status": "ok",
                                       "summary_json": json.dumps({"username": "octocat"}), "claims_json": "[]"})
    with_check = [(r["quality"], r["score"]) for r in scoring.score_candidate(conn, scoring_cid)]
    assert plain == with_check and not any("octocat" in call for call in sent)


# ---- consent and info with the flag ----
def test_flag_off_hides_the_field_and_ignores_a_link(client, conn, token, monkeypatch):
    monkeypatch.delenv("ENABLE_VERIFICATION", raising=False)
    info = client.get(f"/interview/{token}/info").json()
    assert info["verification_enabled"] is False and len(info["notice"]["points"]) == 5
    client.post(f"/interview/{token}/consent", json={"agree": True, "github_url": "https://github.com/octocat"})
    assert list_rows(conn, "candidates")[0]["github_url"] is None


def test_flag_on_adds_the_notice_paragraph_and_stores_the_link(client, conn, token, monkeypatch):
    monkeypatch.setenv("ENABLE_VERIFICATION", "1")
    info = client.get(f"/interview/{token}/info").json()
    assert info["verification_enabled"] is True and info["notice"]["version"] == consent.version(True)
    assert info["notice"]["points"][-1]["heading"].startswith("GitHub")
    response = client.post(f"/interview/{token}/consent", json={
        "agree": True, "notice_version": info["notice"]["version"], "github_url": " https://github.com/octocat "})
    assert response.status_code == 200
    candidate = list_rows(conn, "candidates")[0]
    assert candidate["github_url"] == "https://github.com/octocat" and candidate["consent_version"] == consent.version(True)
    assert "octocat" not in (candidate["redacted_text"] or "")


def test_flag_on_refuses_a_bad_link_and_an_old_notice(client, conn, token, monkeypatch):
    monkeypatch.setenv("ENABLE_VERIFICATION", "1")
    bad = client.post(f"/interview/{token}/consent", json={"agree": True, "github_url": "https://evil.com/x"})
    assert bad.status_code == 400 and "GitHub" in bad.json()["detail"]
    old = client.post(f"/interview/{token}/consent", json={"agree": True, "notice_version": consent.version(False)})
    assert old.status_code == 400
    assert list_rows(conn, "candidates") == [] and get_row(conn, "links", token)["used_count"] == 0


def test_link_is_optional_when_the_flag_is_on(client, conn, token, monkeypatch):
    monkeypatch.setenv("ENABLE_VERIFICATION", "1")
    assert client.post(f"/interview/{token}/consent", json={"agree": True}).status_code == 200
    assert list_rows(conn, "candidates")[0]["github_url"] is None


def test_background_check_calls_verification(conn, monkeypatch):
    called = []
    monkeypatch.setattr(routes_interview.verify_github, "verify_candidate", lambda c, i: called.append(i))
    monkeypatch.setattr(routes_interview, "open_db", lambda: conn)
    routes_interview._verify_in_background(7)
    assert called == [7]


# ---- employer routes ----
def employer_candidate(conn, url="https://github.com/octocat"):
    cid = candidate_with(conn, url=url)
    return conn.execute("SELECT role_id FROM candidates WHERE id = ?", (cid,)).fetchone()[0], cid


def test_routes_are_404_when_the_flag_is_off(client, conn, monkeypatch):
    monkeypatch.delenv("ENABLE_VERIFICATION", raising=False)
    role, cid = employer_candidate(conn)
    assert client.get(f"/report/{role}/{cid}/verification").status_code == 404
    assert client.post(f"/report/{role}/{cid}/verification").status_code == 404


def test_get_returns_the_stored_result(client, conn, monkeypatch):
    monkeypatch.setenv("ENABLE_VERIFICATION", "1")
    fake_skills(monkeypatch, ("Python", "sites in Python"))
    role, cid = employer_candidate(conn)
    empty = client.get(f"/report/{role}/{cid}/verification").json()
    assert empty["result"] is None and empty["github_url"] == "https://github.com/octocat"
    verify_github.verify_candidate(conn, cid, client=fake_github())
    data = client.get(f"/report/{role}/{cid}/verification").json()
    assert data["result"]["claims"][0]["label"] == "verified" and data["result"]["summary"]["username"] == "octocat"


def test_get_checks_the_role_and_candidate(client, conn, monkeypatch):
    monkeypatch.setenv("ENABLE_VERIFICATION", "1")
    role, cid = employer_candidate(conn)
    assert client.get(f"/report/{role + 1}/{cid}/verification").status_code == 404
    assert client.get(f"/report/{role}/999/verification").status_code == 404


def test_post_starts_a_background_check_and_needs_a_link(client, conn, monkeypatch):
    monkeypatch.setenv("ENABLE_VERIFICATION", "1")
    started = []
    monkeypatch.setattr(routes_report, "_verify", lambda cid: started.append(cid))
    role, cid = employer_candidate(conn)
    assert client.post(f"/report/{role}/{cid}/verification").json()["status"] == "checking"
    assert started == [cid]
    role2, no_link = employer_candidate(conn, url=None)
    assert client.post(f"/report/{role2}/{no_link}/verification").status_code == 409


def test_candidate_report_shows_the_link_to_the_employer(client, conn):
    role, cid = employer_candidate(conn)
    assert client.get(f"/report/{role}/{cid}").json()["original"]["github_url"] == "https://github.com/octocat"

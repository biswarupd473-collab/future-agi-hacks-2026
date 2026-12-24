# verify_github.py
# Reads a candidate's PUBLIC GitHub profile and compares it with the skills their resume claims.
# Result labels are verified, claimed or unverified. It is shown to the employer only, is never given to
# the scorer, and never rejects anyone or lowers a score. Off unless ENABLE_VERIFICATION is set.
# It exists to give the employer one more piece of evidence about a claim, without judging the person.
import json
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone

import httpx
from pydantic import BaseModel

from backend.llm import LLMError, call_llm_json, load_prompt
from backend.textutil import quote_in
from backend.tracing import traced_step
from db.database import get_row, insert_row, list_rows

API = "https://api.github.com"
MAX_REPOS_CHECKED = 3        # repos looked at in detail; keeps us far below the 60 requests/hour of an unauthenticated call
MAX_CLAIMS = 15
RECENT_DAYS = 90
TEST_FOLDERS = {"test", "tests", "__tests__", "spec", "specs"}
USERNAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
# Common short names people write for a language, mapped to the name GitHub reports.
ALIASES = {"js": "javascript", "ts": "typescript", "golang": "go", "c plus plus": "c++", "csharp": "c#",
           "py": "python", "node": "javascript", "nodejs": "javascript", "node.js": "javascript"}


class ClaimedSkill(BaseModel):
    """One skill the resume claims, with the exact quote that shows it."""
    skill: str
    quote: str


class ClaimedSkills(BaseModel):
    """What the LLM returns for a resume."""
    skills: list[ClaimedSkill] = []


def enabled() -> bool:
    """True when ENABLE_VERIFICATION is 1, true, yes or on."""
    return os.environ.get("ENABLE_VERIFICATION", "").strip().lower() in ("1", "true", "yes", "on")


def parse_username(url: str) -> str | None:
    """Get the GitHub user name from a profile or repository link.
    Input: text such as "https://github.com/octocat" or "github.com/octocat/hello".
    Output: the user name, or None if it is not a github.com link with a valid name. Only this checked name is ever put
    into an API address, so a pasted link cannot make the server call another host.
    """
    match = re.fullmatch(r"(?:https?://)?(?:www\.)?github\.com/([^/?#\s]+)(?:[/?#].*)?", (url or "").strip(), re.IGNORECASE)
    if not match or not USERNAME.match(match.group(1)) or "--" in match.group(1):
        return None
    return match.group(1)


def _headers() -> dict:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "ai-hiring-agent"}
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class GitHubProblem(Exception):
    """GitHub could not give an answer. kind: no_profile, rate_limited, error."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


def _get(client: httpx.Client, path: str, **params):
    """GET one GitHub API path. Returns parsed JSON, or None for 404 or 409 (empty repository). Raises GitHubProblem for limits or failures."""
    try:
        response = client.get(API + path, params=params, headers=_headers())
    except httpx.HTTPError as error:
        raise GitHubProblem("error") from error
    if response.status_code in (404, 409):  # 409 is how GitHub answers for an empty repository
        return None
    if response.status_code in (403, 429):
        raise GitHubProblem("rate_limited")
    if response.status_code != 200:
        raise GitHubProblem("error")
    return response.json()


def fetch_profile(client: httpx.Client, username: str, now: datetime | None = None) -> dict:
    """Collect public facts: languages, recent commits, tests and README for the latest own repositories.
    Input: an httpx client and a checked user name.
    Output: {"username", "repos_checked", "languages": {name: repo_count}, "recent_commits", "repos_with_tests",
        "repos_with_readme", "repos": [{"name", "language", "pushed_at", "recent_commits", "has_tests", "has_readme"}]}.
    Errors: GitHubProblem("no_profile") if the user has no public repositories or does not exist.
    """
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(days=RECENT_DAYS)).isoformat()
    repos = _get(client, f"/users/{username}/repos", per_page=30, sort="pushed", type="owner")
    own = [r for r in (repos or []) if not r.get("fork")]
    if not own:
        raise GitHubProblem("no_profile")
    languages = Counter(r["language"] for r in own if r.get("language"))
    details = []
    for repo in own[:MAX_REPOS_CHECKED]:
        name = repo["name"]
        commits = _get(client, f"/repos/{username}/{name}/commits", author=username, since=since, per_page=30) or []
        root = _get(client, f"/repos/{username}/{name}/contents/") or []
        names = {item.get("name", "").lower() for item in root if isinstance(item, dict)}
        details.append({
            "name": name, "language": repo.get("language"), "pushed_at": repo.get("pushed_at"),
            "recent_commits": len(commits), "has_tests": bool(names & TEST_FOLDERS),
            "has_readme": any(n.startswith("readme") for n in names)})
    return {"username": username, "repos_checked": len(details), "languages": dict(languages),
            "recent_commits": sum(d["recent_commits"] for d in details),
            "repos_with_tests": sum(d["has_tests"] for d in details),
            "repos_with_readme": sum(d["has_readme"] for d in details), "repos": details}


def extract_claimed_skills(redacted_resume: str) -> list[dict]:
    """Ask the LLM for the skills the resume claims, and keep only those whose quote is really in the resume.
    Output: list of {"skill", "quote"}. Errors: LLMError if the LLM fails.
    """
    if not redacted_resume.strip():
        return []
    with traced_step("extract_claimed_skills"):
        result = call_llm_json(load_prompt("extract_claimed_skills"),
                               [{"role": "user", "content": json.dumps({"resume": redacted_resume}, ensure_ascii=False)}],
                               ClaimedSkills, timeout=90)
    kept, seen = [], set()
    for item in result.skills:
        skill, quote = item.skill.strip(), item.quote.strip()
        if skill and len(skill) <= 40 and skill.lower() not in seen and quote_in(redacted_resume, quote, min_chars=2):
            seen.add(skill.lower())
            kept.append({"skill": skill, "quote": quote})
    return kept[:MAX_CLAIMS]


def label_claims(claims: list[dict], profile: dict | None) -> list[dict]:
    """Give every claimed skill a label.
    verified:   a public repository uses this language (the repository count is the evidence).
    unverified: GitHub was read, but nothing there shows this skill. This only means "not seen", not that the claim is false.
    claimed:    the resume says so and GitHub was not read (no link, no profile, or GitHub did not answer).
    Output: the claims with "label" and "evidence" (a short sentence made by the code).
    """
    languages = {name.lower(): count for name, count in (profile or {}).get("languages", {}).items()}
    labelled = []
    for claim in claims:
        if profile is None:
            labelled.append({**claim, "label": "claimed", "evidence": "GitHub was not checked."})
            continue
        skill = ALIASES.get(claim["skill"].lower(), claim["skill"].lower())
        count = next((n for lang, n in languages.items()
                      if re.search(rf"(?<![\w+#]){re.escape(lang)}(?![\w+#])", skill)), 0)
        if count:
            labelled.append({**claim, "label": "verified", "evidence": f"{count} public repositories use this language."})
        else:
            labelled.append({**claim, "label": "unverified",
                             "evidence": "Not seen in the public repositories. This does not mean the claim is false."})
    return labelled


def verify_candidate(conn: sqlite3.Connection, candidate_id: int, client: httpx.Client | None = None) -> dict:
    """Run the check for one candidate and store the result (replacing an older one).
    Output: the stored verification row (summary and claims parsed into dicts). It reads the candidate's
    github_url and REDACTED resume only. Failures are stored as a status, never raised, so a GitHub outage does not
    affect the interview or scoring.
    """
    candidate = get_row(conn, "candidates", candidate_id)
    username = parse_username(candidate["github_url"] or "")
    status, profile = "no_link", None
    if username:
        owns_client = client is None
        client = client or httpx.Client(timeout=10)
        try:
            profile, status = fetch_profile(client, username), "ok"
        except GitHubProblem as problem:
            status = problem.kind
        finally:
            if owns_client:
                client.close()
    try:
        claims = extract_claimed_skills(candidate["redacted_text"] or "")
    except LLMError:
        claims = []
    conn.execute("DELETE FROM verifications WHERE candidate_id = ?", (candidate_id,))
    insert_row(conn, "verifications", {
        "candidate_id": candidate_id, "status": status,
        "summary_json": json.dumps(profile) if profile else None,
        "claims_json": json.dumps(label_claims(claims, profile))})
    return get_verification(conn, candidate_id)


def get_verification(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    """The stored verification with summary and claims as dicts/lists, or None if none was run."""
    rows = list_rows(conn, "verifications", candidate_id=candidate_id)
    if not rows:
        return None
    row = rows[-1]
    return {"status": row["status"], "checked_at": row["checked_at"],
            "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
            "claims": json.loads(row["claims_json"] or "[]")}

# routes_interview.py
# The candidate-facing routes for the private interview link: the intro/consent page and its info.
# It exists to keep candidate endpoints apart from employer endpoints (different trust level).

import sqlite3
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from backend import (audit, background_check, candidate_qa, consent, documents, interview, realism, verify_github,
                     voluntary)
from backend.deps import get_db, open_db
from backend.links import LinkError, check_link
from db.database import delete_row, get_row

router = APIRouter(prefix="/interview", tags=["interview"])

PAGE = Path(__file__).resolve().parent.parent / "frontend" / "interview.html"

# Candidate-facing errors: 400 bad input, 403 bad session, 409 finished, 503 retry (the answer is saved).
INTERVIEW_STATUS = {"consent": 400, "bad_input": 400, "bad_session": 403, "finished": 409, "retry_needed": 503}

# Invalid links are 404; expired or used-up links are 410 (Gone); a closed interview is 403.
STATUS_BY_KIND = {"invalid": 404, "expired": 410, "used_up": 410, "not_approved": 403}


def _error_page(error: LinkError) -> HTMLResponse:
    """A small friendly page for a bad link. The message is fixed text, never user input."""
    html = ("<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'><title>Interview link</title></head>"
            f"<body style='font-family:sans-serif;max-width:600px;margin:3rem auto'><h1>Interview link</h1><p>{error}</p></body></html>")
    return HTMLResponse(html, status_code=STATUS_BY_KIND[error.kind])


@router.get("/{token}")
def open_interview(token: str, conn: sqlite3.Connection = Depends(get_db)):
    """Show the interview intro and consent page if the link is valid.

    Output: the HTML page, or a friendly HTML error page (404 invalid, 410 expired/used up, 403 closed).
    Opening the page does not use up the link; that happens when a candidate starts (later step).
    """
    try:
        check_link(conn, token)
    except LinkError as error:
        return _error_page(error)
    return FileResponse(PAGE)


@router.get("/{token}/info")
def interview_info(token: str, conn: sqlite3.Connection = Depends(get_db)):
    """Give the page the facts it shows: the job title, how long the interview takes, and the AI-use notice.

    Output: {"title": "...", "minutes": 30 (or the role's own length), "notice": {"version", "points"}}, or {"detail": message} with the same status codes as above.
    Only the title is shared; the brief, scorecard and weights stay private to the employer.
    """
    try:
        link = check_link(conn, token)
    except LinkError as error:
        return JSONResponse({"detail": str(error)}, status_code=STATUS_BY_KIND[error.kind])
    role = get_row(conn, "roles", link["role_id"])
    github = verify_github.enabled()
    channel = interview.role_channel(conn, link["role_id"])
    return {"title": role["title"], "minutes": realism.minutes_for_role(conn, link["role_id"]), "channel": channel, "language": realism.language_for_role(conn, link["role_id"]), "verification_enabled": github,
            "documents_enabled": documents.enabled(),
            "notice": consent.get_notice(github, channel == "voice", documents.enabled(), background_check.enabled())}


# ---- Taking the interview (Prompt 7) ----

class ConsentBody(BaseModel):
    """What the candidate sends to start: consent, optional name/contact, optional pasted background."""
    agree: bool
    display_name: str = ""
    contact: str = ""
    resume_text: str = ""
    notice_version: str = ""
    github_url: str = ""


class AnswerBody(BaseModel):
    """One answer, or retry=True to re-process an answer that is saved but not processed yet."""
    session_key: str
    answer: str = ""
    retry: bool = False
    skip: bool = False  # "I can't answer this question": recorded as no answer and shown to the employer


class VoluntaryBody(BaseModel):
    """Optional details. Every field may be left out or set to "prefer_not_to_say"."""
    session_key: str
    age_band: str | None = None
    gender: str | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
class SessionBody(BaseModel):
    """Just the session key, for resuming or deleting."""
    session_key: str


def _link_or_error(conn: sqlite3.Connection, token: str, must_be_open: bool):
    """Return the link row, or a JSONResponse error. Resuming only needs the link to exist."""
    try:
        if must_be_open:
            return check_link(conn, token)
        link = get_row(conn, "links", token)
        if link is None:
            raise LinkError("invalid", "This interview link is not valid. Please check it with the employer.")
        return link
    except LinkError as error:
        return JSONResponse({"detail": str(error)}, status_code=STATUS_BY_KIND[error.kind])


def _interview_error(error: interview.InterviewError) -> JSONResponse:
    body = {"detail": str(error)}
    if error.kind == "retry_needed":
        body["retry"] = True
    return JSONResponse(body, status_code=INTERVIEW_STATUS[error.kind])


def _score_in_background(candidate_id: int) -> None:
    """Run consistency checks, scoring and the checker after the interview ends (own DB connection)."""
    from backend.pipeline import run_for_candidate
    conn = open_db()
    try:
        run_for_candidate(conn, candidate_id)
    finally:
        conn.close()


def _verify_in_background(candidate_id: int) -> None:
    """Read the candidate's public GitHub profile after the interview (own DB connection). Never affects scoring."""
    conn = open_db()
    try:
        verify_github.verify_candidate(conn, candidate_id)
    finally:
        conn.close()
@router.post("/{token}/consent")
def give_consent(token: str, body: ConsentBody, conn: sqlite3.Connection = Depends(get_db)):
    """Candidate agrees and starts. Output: {session_key, ...first view}. Keep the session key to resume."""
    link = _link_or_error(conn, token, must_be_open=True)
    if isinstance(link, JSONResponse):
        return link
    try:
        session_key, first = interview.start_interview(
            conn, link, body.agree, body.display_name, body.contact, body.resume_text, body.notice_version,
            body.github_url)
    except LinkError as error:
        return JSONResponse({"detail": str(error)}, status_code=STATUS_BY_KIND[error.kind])
    except interview.InterviewError as error:
        return _interview_error(error)
    return {"session_key": session_key, **first}


@router.post("/{token}/answer")
def send_answer(token: str, body: AnswerBody, background: BackgroundTasks,
                conn: sqlite3.Connection = Depends(get_db)):
    """Send one answer. Output: the next question, or done=True (scoring then runs in the background)."""
    link = _link_or_error(conn, token, must_be_open=False)
    if isinstance(link, JSONResponse):
        return link
    try:
        candidate = interview.find_candidate(conn, link, body.session_key)
        result = interview.handle_answer(conn, candidate["id"], body.answer, body.retry, skip=body.skip)
    except interview.InterviewError as error:
        return _interview_error(error)
    if result["done"]:
        background.add_task(_score_in_background, candidate["id"])
        if verify_github.enabled() and candidate["github_url"]:
            background.add_task(_verify_in_background, candidate["id"])
    return result


@router.post("/{token}/resume")
def resume_interview(token: str, body: SessionBody, conn: sqlite3.Connection = Depends(get_db)):
    """Come back to an interview: returns the transcript and the current question."""
    link = _link_or_error(conn, token, must_be_open=False)
    if isinstance(link, JSONResponse):
        return link
    try:
        candidate = interview.find_candidate(conn, link, body.session_key)
    except interview.InterviewError as error:
        return _interview_error(error)
    return interview.view(conn, candidate["id"])


@router.post("/{token}/voluntary")
def save_voluntary(token: str, body: VoluntaryBody, conn: sqlite3.Connection = Depends(get_db)):
    """After the interview, the candidate may add optional details (age band, gender, and height and weight when the
    role needs them). They are counted in group totals only; they never reach scoring or the decision.
    Output: {"saved": true, "fields_given": n}. Errors: 400 for invalid values, 403 for a bad session.
    """
    link = _link_or_error(conn, token, must_be_open=False)
    if isinstance(link, JSONResponse):
        return link
    try:
        candidate = interview.find_candidate(conn, link, body.session_key)
        result = voluntary.save(conn, candidate["id"], body.age_band, body.gender, body.height_cm, body.weight_kg)
    except interview.InterviewError as error:
        return _interview_error(error)
    except voluntary.VoluntaryError as error:
        return JSONResponse({"detail": str(error)}, status_code=400)
    # The log records only that details were given and how many, never their values.
    audit.record(conn, actor="human", actor_label="candidate", action="voluntary_details", role_id=candidate["role_id"],
                 candidate_id=candidate["id"], output={"fields_given": result["fields_given"]})
    return result
class AskBody(BaseModel):
    """A candidate's question about pay, hours, location or start date."""
    session_key: str
    question: str


@router.post("/{token}/ask")
def ask_a_question(token: str, body: AskBody, conn: sqlite3.Connection = Depends(get_db)):
    """The candidate asks about pay, hours, location or start date (only when the employer switched this on).
    Answers come only from the employer's intake, by a fixed lookup in code; anything else gets "I don't know".
    Output: {"answer", "topics", "known"}. Errors: 404 when the role did not switch it on, 400 for an empty or
    over-long question, 403 for a bad session. The question is not stored.
    """
    link = _link_or_error(conn, token, must_be_open=False)
    if isinstance(link, JSONResponse):
        return link
    try:
        candidate = interview.find_candidate(conn, link, body.session_key)
    except interview.InterviewError as error:
        return _interview_error(error)
    if not realism.candidate_qa_enabled(conn, candidate["role_id"]):
        return JSONResponse({"detail": "Questions are not switched on for this interview. Please ask the employer."},
                            status_code=404)
    try:
        return candidate_qa.answer(conn, candidate["role_id"], body.question)
    except candidate_qa.QAError as error:
        return JSONResponse({"detail": str(error)}, status_code=400)


@router.post("/{token}/document")
def upload_document(token: str, session_key: str = Form(...), file: UploadFile = File(...),
                    conn: sqlite3.Connection = Depends(get_db)):
    """After the interview the candidate may upload a picture of a degree or certificate (ENABLE_DOCUMENTS).
    The picture is read in memory and never stored; only credential, issuer and year are kept, for the employer.
    Output: {"readable", "credential", "issuer", "year"}. Errors: 404 when the feature is off, 400 for an unusable file,
    403 for a bad session, 503 if the reading failed (nothing is stored).
    """
    if not documents.enabled():
        return JSONResponse({"detail": "Document upload is switched off."}, status_code=404)
    link = _link_or_error(conn, token, must_be_open=False)
    if isinstance(link, JSONResponse):
        return link
    try:
        candidate = interview.find_candidate(conn, link, session_key)
    except interview.InterviewError as error:
        return _interview_error(error)
    data = file.file.read(documents.MAX_BYTES + 1)
    try:
        row = documents.add_document(conn, candidate["id"], file.filename or "", data)
    except documents.DocumentError as error:
        status = 503 if documents.READ_FAILED in str(error) else 400
        return JSONResponse({"detail": str(error)}, status_code=status)
    audit.record(conn, actor="human", actor_label="candidate", action="document_added", role_id=candidate["role_id"],
                 candidate_id=candidate["id"], output={"document_id": row["id"], "readable": bool(row["readable"])})
    return {"readable": bool(row["readable"]), "credential": row["credential"], "issuer": row["issuer"], "year": row["year"]}


class BackgroundBody(BaseModel):
    """The candidate answers a background check request. full_name is needed only to agree and is never stored."""
    session_key: str
    agree: bool
    full_name: str = ""


@router.post("/{token}/background-check")
def answer_background_check(token: str, body: BackgroundBody, conn: sqlite3.Connection = Depends(get_db)):
    """The candidate agrees to or declines a background check that an employer asked for after shortlisting them.
    Output: {"status": "pending" | "declined"}. Errors: 404 when the feature is off, 409 when nothing is waiting,
    400 for a missing name, 403 for a bad session, 503 when the provider is not configured.
    """
    if not background_check.enabled():
        return JSONResponse({"detail": "Background checks are switched off."}, status_code=404)
    link = _link_or_error(conn, token, must_be_open=False)
    if isinstance(link, JSONResponse):
        return link
    try:
        candidate = interview.find_candidate(conn, link, body.session_key)
        check = background_check.answer(conn, candidate["id"], body.agree, body.full_name)
    except interview.InterviewError as error:
        return _interview_error(error)
    except background_check.BackgroundError as error:
        return JSONResponse({"detail": str(error)}, status_code={"bad_state": 409, "bad_input": 400}.get(error.kind, 503))
    return {"status": check["status"]}


@router.post("/{token}/delete")
def delete_my_data(token: str, body: SessionBody, conn: sqlite3.Connection = Depends(get_db)):
    """The candidate deletes everything stored about them (answers, evidence, scores, flags)."""
    link = _link_or_error(conn, token, must_be_open=False)
    if isinstance(link, JSONResponse):
        return link
    try:
        candidate = interview.find_candidate(conn, link, body.session_key)
    except interview.InterviewError as error:
        return _interview_error(error)
    delete_row(conn, "candidates", candidate["id"])
    audit.record(conn, actor="human", actor_label="candidate", action="data_deleted", role_id=candidate["role_id"],
                 candidate_id=candidate["id"], output={"deleted": True})
    return {"deleted": True}
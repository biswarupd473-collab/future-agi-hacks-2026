# routes_employer.py
# The employer-side API routes: intake, brief generation, editing and approval.
# It exists to keep employer endpoints in one router, separate from the interview and report routes.

import sqlite3

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError

from backend import intake, links, realism, scorecard
from backend.deps import get_db, require_employer
from backend.links import LinkError, create_link
from backend.llm import LLMError
from db.database import create_role, insert_row, update_row

router = APIRouter(prefix="/employer", tags=["employer"], dependencies=[Depends(require_employer)])

MAX_FIELD_CHARS = 5000
CHANNELS = ("text", "voice")
MAX_PHYSICAL_CHARS = 500


@router.post("/intake")
def employer_intake(
    title: str = Form(""),
    work_description: str = Form(""),
    hours: str = Form(""),
    location: str = Form(""),
    pay_range: str = Form(""),
    must_haves: str = Form(""),
    deal_breakers: str = Form(""),
    start_date: str = Form(""),
    success_measures: str = Form(""),
    weights: str = Form(""),
    custom_fields: str = Form(""),
    channel: str = Form("text"),
    physical_requirement: str = Form(""),
    real_task: str = Form(""),
    seniority: str = Form(""),
    scenario_twist: str = Form(""),
    materials: str = Form(""),
    must_have_qualities: str = Form(""),
    candidate_qa: str = Form(""),
    interview_minutes: str = Form(""),
    interview_language: str = Form(""),
    files: list[UploadFile] = File(default=[]),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    """Take the employer's job details, pictures and metrics, and save them as a new role.

    Input (multipart form): job fields, weights as JSON ({"skill": 30, ...}), optional custom_fields as JSON
        ([{"name": "Dress code", "value": "Smart casual"}]; saved with the job conditions), channel ("text" or
        "voice": "voice" turns on dictation and read-aloud in the candidate's browser), physical_requirement (optional
        text, only if the job really needs it; it makes the candidate page offer optional height and weight),
        real_task (optional: one real problem from the job; emails and phone numbers are removed; the brief builder
        builds the skill task and situation questions around it), seniority ("fresher", "junior" or "senior": how deep
        follow-ups go), scenario_twist (optional: a sudden change, added as the last multitask question for every
        candidate), materials (optional text the candidate can read during the interview; skill-task questions are
        written about it), must_have_qualities (optional JSON list of quality keys; a candidate with no score or a score
        under the review limit for one of them is queued for a person, never rejected), candidate_qa ("1" lets candidates ask
        about pay, hours, location and start date; answers come only from these intake fields), interview_minutes (10 to
        60, default 30), interview_language (a language name such as "Hindi"; the questions are written and answered in it; default
        English; the blind-screening rules were built for English, so other languages are redacted less completely),
        and files. Each is saved only when given.
    Output: {"status": "needs_info", "questions": [...]} if something important is missing
        (nothing is saved), else {"status": "ok", "role_id": n, "files": [...]}.
    Errors: HTTP 400 with a readable message for bad files, weights or over-long fields.
    """
    fields = {
        "title": title, "work_description": work_description, "hours": hours,
        "location": location, "pay_range": pay_range, "must_haves": must_haves,
        "deal_breakers": deal_breakers, "start_date": start_date,
        "success_measures": success_measures,
    }
    try:
        if len(physical_requirement) > MAX_PHYSICAL_CHARS:
            raise intake.IntakeError(f"The physical requirement is too long (limit {MAX_PHYSICAL_CHARS} characters).")
        if channel not in CHANNELS:
            raise intake.IntakeError("channel must be \"text\" or \"voice\".")
        for name, value in fields.items():
            if len(value) > MAX_FIELD_CHARS:
                raise intake.IntakeError(f"'{name}' is too long (limit {MAX_FIELD_CHARS} characters).")
        parsed_weights = intake.parse_weights(weights)
        extra = intake.parse_custom_fields(
            custom_fields, {k.lower() for k in fields} | {intake.REAL_TASK_KEY} | realism.RESERVED_KEYS, MAX_FIELD_CHARS)
        task = intake.clean_real_task(real_task, MAX_FIELD_CHARS)
        realistic = {realism.SENIORITY_KEY: realism.clean_seniority(seniority),
                     realism.TWIST_KEY: realism.clean_twist(scenario_twist),
                     realism.MATERIALS_KEY: realism.clean_materials(materials),
                     realism.MUST_HAVE_KEY: realism.clean_must_have_qualities(must_have_qualities),
                     realism.QA_KEY: realism.clean_candidate_qa(candidate_qa),
                     realism.MINUTES_KEY: realism.clean_interview_minutes(interview_minutes),
                     realism.LANGUAGE_KEY: realism.clean_interview_language(interview_language)}

        # Browsers send an empty part when no file was chosen; ignore those.
        uploads = [f for f in files if f.filename]
        if len(uploads) > intake.MAX_FILES:
            raise intake.IntakeError(f"Too many files. The limit is {intake.MAX_FILES}.")
        loaded = []
        for upload in uploads:
            data = upload.file.read(intake.MAX_FILE_BYTES + 1)
            kind, ext, mime = intake.detect_file_type(upload.filename, data)
            loaded.append((kind, ext, mime, data))

        questions = intake.clarifying_questions(fields, parsed_weights, bool(loaded))
        if questions:
            return {"status": "needs_info", "questions": questions}

        # Read every file before saving anything, so a failure leaves no half-saved role.
        texts = [intake.extract_text(kind, mime, data) for kind, _, mime, data in loaded]
    except intake.IntakeError as error:
        raise HTTPException(status_code=400, detail=str(error))

    role_id = create_role(
        conn, title,
        conditions={**{k: v.strip() for k, v in fields.items() if k not in ("title", "success_measures")}, **extra,
                    # Saved only when given, so roles without a real task look exactly as before.
                    **({intake.REAL_TASK_KEY: task} if task else {}),
                    **{key: value for key, value in realistic.items() if value}},
        metrics={"success_measures": success_measures.strip(), "weights": parsed_weights})
    update_row(conn, "roles", role_id, {"channel": channel, "physical_requirement": physical_requirement.strip() or None})
    saved = []
    for (kind, ext, _, data), text in zip(loaded, texts):
        path = intake.save_upload(role_id, ext, data)
        file_id = insert_row(conn, "role_files",
                             {"role_id": role_id, "type": kind, "path": path, "extracted_text": text})
        saved.append({"id": file_id, "type": kind, "extracted_text": text,
                      "warning": "No text found in this file." if not text else None})
    return {"status": "ok", "role_id": role_id, "files": saved}


# ---- Role brief and scorecard (Prompt 4) ----

def _need_role(conn: sqlite3.Connection, role_id: int) -> dict:
    """Return the saved plan of a role, or raise HTTP 404 if the role does not exist."""
    plan = scorecard.load_plan(conn, role_id)
    if plan is None:
        raise HTTPException(status_code=404, detail="Role not found.")
    return plan


@router.post("/generate/{role_id}")
def generate_brief(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Ask the LLM to write the role brief and scorecard from the saved intake.

    Output: the saved plan (brief, scorecard, approved=false). Replaces any earlier version,
    so the employer must approve again. HTTP 502 if the LLM fails, 400 if weights are missing.
    """
    _need_role(conn, role_id)
    try:
        scorecard.generate_for_role(conn, role_id)
    except scorecard.ScorecardError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error))
    return scorecard.load_plan(conn, role_id)


@router.get("/brief/{role_id}")
def get_brief(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Show the saved brief and scorecard. brief and scorecard are null until generated."""
    return _need_role(conn, role_id)


@router.put("/brief/{role_id}")
def edit_brief(role_id: int, payload: dict = Body(...),
               conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Save the employer's edits to the brief and scorecard.

    Input: {"brief": {...}, "scorecard": {...}}. Weights are re-scaled to sum to 100.
    Output: the saved plan, with approved=false (edits need a new approval).
    Errors: HTTP 400 with a readable message if the content is invalid or breaks a fairness rule.
    """
    _need_role(conn, role_id)
    try:
        brief = scorecard.RoleBrief.model_validate(payload.get("brief"))
        card = scorecard.Scorecard.model_validate(payload.get("scorecard"))
        card.weights = scorecard.normalize_weights(card.weights)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise HTTPException(status_code=400, detail=f"Invalid {where}: {first['msg']}")
    except scorecard.ScorecardError as error:
        raise HTTPException(status_code=400, detail=str(error))
    scorecard.save_plan(conn, role_id, brief, card)
    return scorecard.load_plan(conn, role_id)


@router.post("/approve/{role_id}")
def approve_brief(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Record the human employer's approval of the brief and scorecard."""
    _need_role(conn, role_id)
    try:
        scorecard.approve(conn, role_id)
    except scorecard.ScorecardError as error:
        raise HTTPException(status_code=409, detail=str(error))
    return scorecard.load_plan(conn, role_id)


# ---- Interview link (Prompt 5) ----

@router.post("/link/{role_id}")
def create_interview_link(role_id: int, request: Request, payload: dict = Body(default={}),
                          conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Create a private interview link for an approved role.

    Input (optional JSON): {"expires_in_hours": 72, "max_uses": 50}.
    Output: {"url", "token", "expires_at", "max_uses"}. The url is the address to share with candidates.
    Errors: 404 unknown role, 409 role not approved, 400 numbers out of range or not whole numbers.
    """
    _need_role(conn, role_id)
    options = {}
    for name, default in (("expires_in_hours", links.DEFAULT_EXPIRY_HOURS), ("max_uses", links.DEFAULT_MAX_USES)):
        value = payload.get(name, default)
        # bool is a subclass of int in Python, so exclude it explicitly.
        if isinstance(value, bool) or not isinstance(value, int):
            raise HTTPException(status_code=400, detail=f"{name} must be a whole number.")
        options[name] = value
    try:
        link = create_link(conn, role_id, **options)
    except LinkError as error:
        status = 409 if error.kind == "not_approved" else 400
        raise HTTPException(status_code=status, detail=str(error))
    link["url"] = f"{str(request.base_url).rstrip('/')}/interview/{link['token']}"
    return link

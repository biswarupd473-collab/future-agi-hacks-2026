# documents.py
# Reads a degree or certificate picture that a candidate chooses to upload after the interview, and keeps only
# the credential, issuer and year. The picture is read in memory and never stored. The result is shown to the
# employer only, is never given to the scorer, and never rejects anyone or changes a score. Off unless ENABLE_DOCUMENTS is set.
# It exists to give the employer one more piece of evidence about an education claim, without judging the person.
import base64
import os
import re
import sqlite3

from pydantic import BaseModel

from backend.intake import IntakeError, detect_file_type
from backend.llm import LLMError, call_llm_json, load_prompt
from backend.textutil import normalize
from backend.tracing import traced_step
from db.database import get_row, insert_row, list_rows

MAX_BYTES = 5 * 1024 * 1024
MAX_DOCUMENTS = 3
MAX_FIELD_CHARS = 120
DOC_TYPES = ("degree", "diploma", "certificate", "other")
READ_FAILED = "We could not read that picture just now."
MATCH_SHARE = 0.6   # share of the credential's words that must appear in the resume to count as "found"


class DocumentError(Exception):
    """The upload cannot be used. The message is safe to show to the candidate."""


class DocumentReading(BaseModel):
    """What the vision model returns for one picture."""
    readable: bool = False
    doc_type: str = "other"
    credential: str = ""
    issuer: str = ""
    year: str = ""


def enabled() -> bool:
    """True when ENABLE_DOCUMENTS is 1, true, yes or on."""
    return os.environ.get("ENABLE_DOCUMENTS", "").strip().lower() in ("1", "true", "yes", "on")


def _clean(text: str) -> str:
    """One line, no control characters, at most MAX_FIELD_CHARS. The text came from a picture, so it is only ever shown as text."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", text or "").strip()[:MAX_FIELD_CHARS]


def read_document(data: bytes, mime: str) -> dict:
    """Ask the vision model what the document says.
    Output: {"readable", "doc_type", "credential", "issuer", "year"} with cleaned values. A year that is not 4 digits is dropped
    and an unknown type becomes "other". Errors: DocumentError if the model cannot be reached or answers badly.
    """
    data_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Read this document."},
        {"type": "image_url", "image_url": {"url": data_url}}]}]
    try:
        with traced_step("read_document"):
            reading = call_llm_json(load_prompt("read_document"), messages, DocumentReading, timeout=90)
    except LLMError:
        raise DocumentError(READ_FAILED + " You can skip this step or try again later.")
    year = _clean(reading.year)
    return {"readable": bool(reading.readable), "doc_type": reading.doc_type if reading.doc_type in DOC_TYPES else "other",
            "credential": _clean(reading.credential), "issuer": _clean(reading.issuer),
            "year": year if re.fullmatch(r"(19|20)\d{2}", year) else ""}


def match_resume(credential: str, resume: str) -> str:
    """Does the candidate's own resume mention this credential? This is plain word matching in code, not an LLM.
    Output: "found_in_resume" (at least 60% of the credential's words of 4+ letters appear), "not_in_resume" (the resume
    has text but not these words) or "unclear" (no credential read, or no resume to compare with). It says nothing about
    whether the document is genuine.
    """
    words = [w for w in re.findall(r"[a-z]{4,}", normalize(credential))]
    if not words or not (resume or "").strip():
        return "unclear"
    text = normalize(resume)
    found = sum(1 for w in words if w in text)
    return "found_in_resume" if found / len(words) >= MATCH_SHARE else "not_in_resume"


def add_document(conn: sqlite3.Connection, candidate_id: int, filename: str, data: bytes) -> dict:
    """Read one uploaded picture and store the details (never the picture).
    Input: candidate id, the original file name (only used for the file-type check) and the bytes.
    Output: the stored row as a dict. Errors: DocumentError for an unfinished interview, too many documents, a file that is not
    a small picture, or a model failure (nothing is stored then).
    """
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None or candidate["status"] == "in_progress":
        raise DocumentError("You can add a document after you finish the interview.")
    if len(list_rows(conn, "documents", candidate_id=candidate_id)) >= MAX_DOCUMENTS:
        raise DocumentError(f"You can add at most {MAX_DOCUMENTS} documents.")
    if len(data) > MAX_BYTES:
        raise DocumentError("That picture is too big. The limit is 5 MB.")
    try:
        kind, _, mime = detect_file_type(filename, data)
    except IntakeError as error:
        raise DocumentError(str(error))
    if kind != "image":
        raise DocumentError("Please upload a picture (PNG, JPG, GIF or WEBP) of the document.")
    reading = read_document(data, mime)
    # The employer's original resume is compared in code only; it never goes to the model.
    match = match_resume(reading["credential"], candidate["original_text"] or "") if reading["readable"] else "unclear"
    row_id = insert_row(conn, "documents", {
        "candidate_id": candidate_id, "doc_type": reading["doc_type"], "credential": reading["credential"],
        "issuer": reading["issuer"], "year": reading["year"], "readable": int(reading["readable"]), "claim_match": match})
    return get_row(conn, "documents", row_id)


def list_documents(conn: sqlite3.Connection, candidate_id: int) -> list[dict]:
    """The stored details of a candidate's documents, oldest first (employer view)."""
    return [{"id": r["id"], "doc_type": r["doc_type"], "credential": r["credential"], "issuer": r["issuer"],
             "year": r["year"], "readable": bool(r["readable"]), "claim_match": r["claim_match"], "created_at": r["created_at"]}
            for r in list_rows(conn, "documents", candidate_id=candidate_id)]

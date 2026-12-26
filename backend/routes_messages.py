# routes_messages.py
# Employer routes for drafting, editing and approving candidate messages.
# It exists so the human approves every message; there is deliberately no "send" route.

import sqlite3

from fastapi import APIRouter, Body, Depends, HTTPException

from backend import messages
from backend.deps import get_db, require_employer
from db.database import list_rows

router = APIRouter(prefix="/message", tags=["messages"], dependencies=[Depends(require_employer)])

STATUS = {"not_found": 404, "decision_needed": 409, "bad_input": 400, "state": 409}


def _raise(error: messages.MessageError):
    raise HTTPException(status_code=STATUS[error.kind], detail=str(error))


@router.post("/{candidate_id}/draft")
def draft(candidate_id: int, payload: dict = Body(...), conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Draft a message. Input: {"kind": "...", "details": "optional text"}. Output: the saved draft."""
    try:
        return messages.draft_message(conn, candidate_id, str(payload.get("kind", "")),
                                      str(payload.get("details") or ""))
    except messages.MessageError as error:
        _raise(error)


@router.get("/{candidate_id}")
def list_for_candidate(candidate_id: int, conn: sqlite3.Connection = Depends(get_db)) -> list[dict]:
    """All drafts and approved messages for a candidate."""
    return list_rows(conn, "messages", candidate_id=candidate_id)


@router.put("/item/{message_id}")
def edit(message_id: int, payload: dict = Body(...), conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Edit a message's text (sets it back to draft)."""
    try:
        return messages.edit_message(conn, message_id, str(payload.get("body", "")))
    except messages.MessageError as error:
        _raise(error)


@router.post("/item/{message_id}/approve")
def approve(message_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Approve a message so it can be copied."""
    try:
        return messages.approve_message(conn, message_id)
    except messages.MessageError as error:
        _raise(error)

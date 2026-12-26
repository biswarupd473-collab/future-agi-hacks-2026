# routes_calibration.py
# Employer routes for calibration: add sample answers with your own score, run the agent's scorer on them,
# and read the gap. It exists so an employer can check the agent's judgement against theirs.
import sqlite3
from fastapi import APIRouter, Body, Depends, HTTPException
from backend import calibration, references
from backend.deps import get_db, require_employer
from backend.llm import LLMError
from db.database import get_row

router = APIRouter(prefix="/calibration", tags=["calibration"], dependencies=[Depends(require_employer)])
STATUS = {"not_found": 404, "bad_input": 400, "conflict": 409}


def _raise(error: calibration.CalibrationError):
    raise HTTPException(status_code=STATUS[error.kind], detail=str(error))


@router.get("/{role_id}")
def get_report(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Samples and the gap report of a role. Output: see calibration.report(). 404 if the role is missing."""
    if get_row(conn, "roles", role_id) is None:
        raise HTTPException(status_code=404, detail="Role not found.")
    return calibration.report(conn, role_id)


@router.post("/{role_id}/samples")
def add(role_id: int, payload: dict = Body(...), conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Add a sample. Input: {"quality", "answer", "human_score"}. Output: the saved sample."""
    try:
        return calibration.add_sample(conn, role_id, str(payload.get("quality", "")),
                                      str(payload.get("answer", "")), payload.get("human_score"))
    except calibration.CalibrationError as error:
        _raise(error)


@router.post("/{role_id}/run")
def run(role_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Score all samples with the agent's scorer (uses the LLM). 502 if the LLM fails; finished samples are kept."""
    try:
        return calibration.run_calibration(conn, role_id)
    except calibration.CalibrationError as error:
        _raise(error)
    except LLMError:
        raise HTTPException(status_code=502, detail="The scoring service did not answer. Samples already scored are kept; try again.")


@router.put("/{role_id}/reference")
def save_reference(role_id: int, payload: dict = Body(...), conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Save or replace one example answer. Input: {"quality", "level": "strong"|"weak", "answer"}. Output: the saved row."""
    try:
        return references.set_reference(conn, role_id, str(payload.get("quality", "")),
                                        str(payload.get("level", "")), str(payload.get("answer", "")))
    except references.ReferenceError as error:
        raise HTTPException(status_code=STATUS[error.kind], detail=str(error))


@router.delete("/{role_id}/reference/{quality}/{level}")
def delete_reference(role_id: int, quality: str, level: str, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Delete one example answer."""
    try:
        references.remove_reference(conn, role_id, quality, level)
    except references.ReferenceError as error:
        raise HTTPException(status_code=STATUS[error.kind], detail=str(error))
    return {"deleted": True}


@router.delete("/item/{sample_id}")
def remove(sample_id: int, conn: sqlite3.Connection = Depends(get_db)) -> dict:
    """Delete one sample."""
    try:
        calibration.delete_sample(conn, sample_id)
    except calibration.CalibrationError as error:
        _raise(error)
    return {"deleted": True}

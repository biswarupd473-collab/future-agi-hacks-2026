# routes_interview.py
# The candidate-facing routes for the private interview link: the intro/consent page and its info.
# It exists to keep candidate endpoints apart from employer endpoints (different trust level).

import sqlite3
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from backend.deps import get_db
from backend.links import LinkError, check_link
from db.database import get_row

router = APIRouter(prefix="/interview", tags=["interview"])

PAGE = Path(__file__).resolve().parent.parent / "frontend" / "interview.html"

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
    """Give the page the facts it shows: the job title and how long the interview takes.

    Output: {"title": "...", "minutes": 30}, or {"detail": message} with the same status codes as above.
    Only the title is shared; the brief, scorecard and weights stay private to the employer.
    """
    try:
        link = check_link(conn, token)
    except LinkError as error:
        return JSONResponse({"detail": str(error)}, status_code=STATUS_BY_KIND[error.kind])
    role = get_row(conn, "roles", link["role_id"])
    return {"title": role["title"], "minutes": 30}

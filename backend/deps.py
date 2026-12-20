# deps.py
# FastAPI dependencies shared by all routes: the database connection and the employer access check.
# It exists so routes get a fresh connection per request, tests can swap the database,
# and candidate data is never open to the whole internet.

import hmac
import os
import sqlite3
from pathlib import Path

from fastapi import HTTPException, Request

from db.database import DEFAULT_DB_PATH, get_connection

# Client addresses that count as "this machine". "testclient" is what FastAPI's test client reports.
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def db_path() -> Path:
    """The database file: HIRING_DB_PATH from the environment, else the default file."""
    return Path(os.environ.get("HIRING_DB_PATH", DEFAULT_DB_PATH))


def open_db() -> sqlite3.Connection:
    """Open a connection outside a request (for example in a background task). The caller closes it."""
    return get_connection(db_path())


def get_db():
    """Open a database connection for one request and close it afterwards.

    Output: yields a sqlite3 connection.
    """
    conn = open_db()
    try:
        yield conn
    finally:
        conn.close()


def require_employer(request: Request) -> None:
    """Allow only the employer to use employer routes.

    If EMPLOYER_TOKEN is set, the request must send the same value in the X-Employer-Token header.
    If it is not set, only requests from this machine are allowed (local development).
    Errors: HTTP 401 for a wrong or missing token, HTTP 403 for a non-local request without a configured token.
    """
    expected = os.environ.get("EMPLOYER_TOKEN", "")
    if expected:
        given = request.headers.get("x-employer-token", "")
        if not hmac.compare_digest(given.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="Employer access token is missing or wrong.")
        return
    host = request.client.host if request.client else ""
    # Port-forwarding tools (ngrok, cloudflared, VS Code tunnels) connect from this machine, so every
    # request looks local. They add forwarding headers, which means the request really came from outside.
    forwarded = any(request.headers.get(h) for h in ("x-forwarded-for", "forwarded", "x-forwarded-host"))
    if forwarded or host not in LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="Employer pages are only open locally until EMPLOYER_TOKEN is set.")

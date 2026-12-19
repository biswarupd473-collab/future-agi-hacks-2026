# links.py
# Creates and checks private interview links (random token, expiry time, maximum uses).
# It exists so link rules live in one place and are the same for every route that uses a token.

import secrets
import sqlite3
from datetime import datetime, timedelta, timezone

from db.database import get_row, insert_row

DEFAULT_EXPIRY_HOURS = 72
MAX_EXPIRY_HOURS = 24 * 30
DEFAULT_MAX_USES = 50
MAX_MAX_USES = 1000


class LinkError(Exception):
    """A link cannot be created or used. 'kind' is invalid, expired, used_up or not_approved."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def create_link(conn: sqlite3.Connection, role_id: int, expires_in_hours: int = DEFAULT_EXPIRY_HOURS,
                max_uses: int = DEFAULT_MAX_USES) -> dict:
    """Make a new interview link for an approved role.

    Input: role id, hours until it expires (1 to 720), and how many candidates may use it (1 to 1000).
    Output: {"token", "expires_at", "max_uses"}.
    Errors: LinkError("invalid") if the role does not exist or numbers are out of range;
            LinkError("not_approved") if the employer has not approved the brief and scorecard.
    """
    role = get_row(conn, "roles", role_id)
    if role is None:
        raise LinkError("invalid", "Role not found.")
    if not role["approved"]:
        raise LinkError("not_approved", "Approve the role brief and scorecard before creating a link.")
    if not 1 <= expires_in_hours <= MAX_EXPIRY_HOURS:
        raise LinkError("invalid", f"expires_in_hours must be from 1 to {MAX_EXPIRY_HOURS}.")
    if not 1 <= max_uses <= MAX_MAX_USES:
        raise LinkError("invalid", f"max_uses must be from 1 to {MAX_MAX_USES}.")

    # 32 random bytes = 256 bits, so the token cannot be guessed.
    token = secrets.token_urlsafe(32)
    expires_at = (datetime.now(timezone.utc) + timedelta(hours=expires_in_hours)).isoformat()
    insert_row(conn, "links", {"token": token, "role_id": role_id,
                               "expires_at": expires_at, "max_uses": max_uses})
    return {"token": token, "expires_at": expires_at, "max_uses": max_uses}


def consume_use(conn: sqlite3.Connection, token: str) -> bool:
    """Use up one use of a link, in a single step so two candidates cannot both take the last use.

    Output: True if a use was taken, False if none were left.
    """
    cursor = conn.execute(
        "UPDATE links SET used_count = used_count + 1 WHERE token = ? AND used_count < max_uses", (token,))
    conn.commit()
    return cursor.rowcount == 1


def check_link(conn: sqlite3.Connection, token: str) -> dict:
    """Check that a token is real, not expired and not used up.

    Input: the token from the URL.
    Output: the link row (token, role_id, expires_at, max_uses, used_count).
    Errors: LinkError with kind invalid, expired, used_up or not_approved, and a message safe to show.
    A link also stops working if the role is no longer approved (for example it was edited).
    """
    link = get_row(conn, "links", token)
    if link is None:
        raise LinkError("invalid", "This interview link is not valid. Please check it with the employer.")
    if datetime.fromisoformat(link["expires_at"]) <= datetime.now(timezone.utc):
        raise LinkError("expired", "This interview link has expired. Please ask the employer for a new one.")
    if link["used_count"] >= link["max_uses"]:
        raise LinkError("used_up", "This interview link has already been used the maximum number of times.")
    role = get_row(conn, "roles", link["role_id"])
    if role is None or not role["approved"]:
        raise LinkError("not_approved", "This interview is not open right now. Please ask the employer.")
    return link

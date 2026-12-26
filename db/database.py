# database.py
# Creates the SQLite tables and gives simple functions to add and read rows.
# It exists so all database code lives in one place, away from the API routes.

import json
import sqlite3
from pathlib import Path

# Default database file (ignored by git through *.db in .gitignore).
DEFAULT_DB_PATH = Path(__file__).parent / "hiring.db"

# Tables follow MASTER_PLAN.txt section 8. Child tables use ON DELETE CASCADE,
# so deleting a candidate also deletes their turns, evidence, scores and flags
# (needed for the "delete my data" request).
SCHEMA = """
CREATE TABLE IF NOT EXISTS roles (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    title           TEXT NOT NULL,
    brief_json      TEXT,
    conditions_json TEXT,
    metrics_json    TEXT,
    approved        INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS role_files (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id        INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    type           TEXT NOT NULL CHECK (type IN ('image', 'pdf', 'text')),
    path           TEXT,
    extracted_text TEXT
);

CREATE TABLE IF NOT EXISTS scorecards (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id            INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    qualities_json     TEXT,
    weights_json       TEXT,
    question_plan_json TEXT
);

CREATE TABLE IF NOT EXISTS links (
    token      TEXT PRIMARY KEY,
    role_id    INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    expires_at TEXT,
    max_uses   INTEGER NOT NULL DEFAULT 1,
    used_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS candidates (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id       INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    redacted_text TEXT,
    original_text TEXT,
    consent       INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'new',
    session_hash  TEXT,
    progress_json TEXT,
    started_at    TEXT,
    display_name  TEXT,
    contact       TEXT
);

CREATE TABLE IF NOT EXISTS interview_turns (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    state        TEXT NOT NULL,
    speaker      TEXT NOT NULL CHECK (speaker IN ('agent', 'candidate')),
    text         TEXT NOT NULL,
    turn_no      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    quality      TEXT NOT NULL,
    quote        TEXT NOT NULL,
    turn_no      INTEGER NOT NULL,
    strength     TEXT
);

-- score is NULL when the answer is "INSUFFICIENT EVIDENCE" (not the same as 0).
CREATE TABLE IF NOT EXISTS scores (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id   INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    quality        TEXT NOT NULL,
    score          REAL CHECK (score IS NULL OR (score >= 0 AND score <= 5)),
    confidence     TEXT CHECK (confidence IN ('high', 'medium', 'low')),
    reason         TEXT,
    checker_status TEXT,
    evidence_ids   TEXT,
    checker_note   TEXT
);

CREATE TABLE IF NOT EXISTS flags (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    type         TEXT NOT NULL,
    note         TEXT
);

CREATE TABLE IF NOT EXISTS decisions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    decision     TEXT NOT NULL CHECK (decision IN ('shortlist', 'ask_more', 'reject')),
    by_human     TEXT NOT NULL,
    time         TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Drafted messages to candidates. Nothing is shared until a human approves (status = approved).
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    kind         TEXT NOT NULL CHECK (kind IN ('thank_you', 'shortlist', 'not_selected', 'schedule', 'feedback')),
    body         TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'approved')),
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- Append-only record of what the AI and people did. No foreign keys on purpose: deleting a candidate
-- or role must not delete the proof of what happened. Rows hold only ids, scores and hashes (see backend/audit.py).
CREATE TABLE IF NOT EXISTS audit_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id        INTEGER,
    candidate_id   INTEGER,
    actor          TEXT NOT NULL CHECK (actor IN ('agent', 'human')),
    actor_label    TEXT,
    action         TEXT NOT NULL,
    model          TEXT,
    prompt_version TEXT,
    inputs_hash    TEXT,
    output_json    TEXT NOT NULL,
    created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;

-- Candidates a person should look at closely. An item closes only when a person records a decision with a reason.
-- It has a candidate foreign key, so it is deleted with the candidate (it holds the person's reason text).
CREATE TABLE IF NOT EXISTS review_items (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id      INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    reasons_json TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
    decision_id  INTEGER,
    close_reason TEXT,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    closed_at    TEXT
);

-- Public GitHub facts for the employer only (never sent to the scorer). Deleted with the candidate.
CREATE TABLE IF NOT EXISTS verifications (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    source       TEXT NOT NULL DEFAULT 'github',
    status       TEXT NOT NULL CHECK (status IN ('ok', 'no_profile', 'rate_limited', 'error', 'no_link')),
    summary_json TEXT,
    claims_json  TEXT,
    checked_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Saved aggregate statistics of a role, so later reports can show drift. Holds no candidate ids and no demographics.
CREATE TABLE IF NOT EXISTS fairness_snapshots (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id    INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    n          INTEGER NOT NULL,
    stats_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Optional self-reported details. Kept apart from scoring: no scorer, review, message or report-page code reads age_band or gender.
-- They are only counted in group totals by backend/fairness.py. Deleted with the candidate.
CREATE TABLE IF NOT EXISTS voluntary_profiles (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL UNIQUE REFERENCES candidates(id) ON DELETE CASCADE,
    age_band     TEXT,
    gender       TEXT,
    height_cm    REAL,
    weight_kg    REAL,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Details read from a degree or certificate picture. The picture itself is never stored. Employer-only, never scored.
CREATE TABLE IF NOT EXISTS documents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    doc_type     TEXT,
    credential   TEXT,
    issuer       TEXT,
    year         TEXT,
    readable     INTEGER NOT NULL DEFAULT 1,
    claim_match  TEXT NOT NULL DEFAULT 'unclear' CHECK (claim_match IN ('found_in_resume', 'not_in_resume', 'unclear')),
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Background checks: asked for by a person after a shortlist decision, and only run after the candidate agrees.
-- No name, date of birth or other identifier is stored here, only the provider's reference and a result code.
CREATE TABLE IF NOT EXISTS background_checks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    requested_by TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'requested'
                 CHECK (status IN ('requested', 'declined', 'pending', 'clear', 'needs_review', 'failed')),
    provider     TEXT,
    reference    TEXT,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at   TEXT
);
-- Where a shortlisted candidate is in the process, recorded by a person (see backend/stages.py). decision_id ties
-- the mark to the shortlist decision it was made under, so a later decision starts the path again.
CREATE TABLE IF NOT EXISTS candidate_stages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
    stage        TEXT NOT NULL CHECK (stage IN ('conversation', 'offer')),
    decision_id  INTEGER NOT NULL,
    by_human     TEXT NOT NULL,
    time         TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- How a hire went, recorded by a person after an offer (backend/outcomes.py). Used only to compare with the agent's scores.
CREATE TABLE IF NOT EXISTS candidate_outcomes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL UNIQUE REFERENCES candidates(id) ON DELETE CASCADE,
    outcome      TEXT NOT NULL CHECK (outcome IN ('good', 'mixed', 'poor')),
    by_human     TEXT NOT NULL,
    updated_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- One strong and one weak example answer per quality, written or chosen by the employer (backend/references.py).
-- The scorer sees them as a yardstick only. Redacted text, deleted with the role.
CREATE TABLE IF NOT EXISTS reference_answers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id     INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    quality     TEXT NOT NULL,
    level       TEXT NOT NULL CHECK (level IN ('strong', 'weak')),
    answer_text TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (role_id, quality, level)
);
-- Sample answers the employer scored by hand, to compare with the agent's scorer (backend/calibration.py).
-- Holds redacted sample text only, no real candidate data. Deleted with the role.
CREATE TABLE IF NOT EXISTS calibration_samples (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    role_id      INTEGER NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
    quality      TEXT NOT NULL,
    answer_text  TEXT NOT NULL,
    human_score  REAL NOT NULL CHECK (human_score >= 0 AND human_score <= 5),
    agent_score  REAL CHECK (agent_score IS NULL OR (agent_score >= 0 AND agent_score <= 5)),
    agent_reason TEXT,
    scored       INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


# Columns added after the first version. Old database files get them through _migrate().
MIGRATIONS = [
    ("candidates", "session_hash", "TEXT"), ("candidates", "progress_json", "TEXT"),
    ("candidates", "started_at", "TEXT"), ("candidates", "display_name", "TEXT"),
    ("candidates", "contact", "TEXT"), ("scores", "evidence_ids", "TEXT"),
    ("scores", "checker_note", "TEXT"),
    ("candidates", "consent_version", "TEXT"), ("candidates", "consent_at", "TEXT"),
    ("candidates", "github_url", "TEXT"), ("roles", "channel", "TEXT NOT NULL DEFAULT 'text'"), ("roles", "physical_requirement", "TEXT"),
]


def _allow_feedback_messages(conn: sqlite3.Connection) -> None:
    """Let an older database accept message kind "feedback". SQLite cannot change a CHECK in place, so the
    table is rebuilt with the same columns and rows. Nothing happens if the table already allows it."""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages'").fetchone()
    if row is None or "'feedback'" in row["sql"]:
        return
    new_sql = row["sql"].replace("'schedule')", "'schedule', 'feedback')")
    if new_sql == row["sql"]:
        return  # a shape we do not know: leave it alone rather than guess
    conn.execute("ALTER TABLE messages RENAME TO messages_old")
    conn.execute(new_sql)
    conn.execute("INSERT INTO messages SELECT * FROM messages_old")
    conn.execute("DROP TABLE messages_old")
    conn.commit()
def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns that an older database file does not have yet (CREATE TABLE IF NOT EXISTS skips them)."""
    for table, column, kind in MIGRATIONS:
        existing = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    conn.commit()
    _allow_feedback_messages(conn)


def get_connection(db_path=DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and make sure the tables exist.

    Input: db_path, a file path or ":memory:" for tests.
    Output: a connection whose rows can be read like dicts.
    """
    # check_same_thread=False: FastAPI may open the connection on one worker thread and use
    # it on another. Each request gets its own connection, so it is never shared.
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # SQLite ignores foreign keys unless this is switched on per connection.
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    """Return the column names of a table, or raise ValueError if it does not exist.

    Table and column names cannot be sent as SQL parameters, so every name is
    checked against the real schema before it is put into a query.
    """
    # PRAGMA table_info does not accept parameters, so check the name first.
    known = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")}
    if table not in known:
        raise ValueError(f"Unknown table: {table}")
    return [r["name"] for r in conn.execute(f"PRAGMA table_info({table})")]


def insert_row(conn: sqlite3.Connection, table: str, values: dict):
    """Insert one row and return its new id (or the token for the links table).

    Input: table name and a dict of column -> value.
    Output: the row id. Raises ValueError for unknown table or column names.
    """
    columns = _columns(conn, table)
    unknown = [c for c in values if c not in columns]
    if unknown:
        raise ValueError(f"Unknown column(s) for {table}: {unknown}")
    if not values:
        raise ValueError("No values given")
    names = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    cursor = conn.execute(
        f"INSERT INTO {table} ({names}) VALUES ({marks})", list(values.values()))
    conn.commit()
    # links uses its token as the primary key, so return that instead of rowid.
    return values["token"] if table == "links" else cursor.lastrowid


def get_row(conn: sqlite3.Connection, table: str, row_id) -> dict | None:
    """Read one row by its primary key (id, or token for links).

    Input: table name and the key value.
    Output: the row as a dict, or None if it does not exist.
    """
    key = "token" if table == "links" else "id"
    if key not in _columns(conn, table):
        raise ValueError(f"Table {table} has no {key} column")
    row = conn.execute(f"SELECT * FROM {table} WHERE {key} = ?", (row_id,)).fetchone()
    return dict(row) if row else None


def update_row(conn: sqlite3.Connection, table: str, row_id, values: dict) -> bool:
    """Change columns of one row, found by its primary key (id, or token for links).

    Input: table name, the key value, and a dict of column -> new value.
    Output: True if a row was changed, False if no row has that key.
    Errors: ValueError for unknown table/column names or an empty values dict.
    """
    key = "token" if table == "links" else "id"
    columns = _columns(conn, table)
    unknown = [c for c in values if c not in columns]
    if unknown or not values:
        raise ValueError(f"Bad columns for {table}: {unknown or 'none given'}")
    assignments = ", ".join(f"{c} = ?" for c in values)
    cursor = conn.execute(
        f"UPDATE {table} SET {assignments} WHERE {key} = ?", [*values.values(), row_id])
    conn.commit()
    return cursor.rowcount > 0


def delete_row(conn: sqlite3.Connection, table: str, row_id) -> bool:
    """Delete one row by primary key (id, or token for links). Child rows go too (ON DELETE CASCADE).

    Output: True if a row was deleted, False if none had that key.
    """
    key = "token" if table == "links" else "id"
    if key not in _columns(conn, table):
        raise ValueError(f"Table {table} has no {key} column")
    cursor = conn.execute(f"DELETE FROM {table} WHERE {key} = ?", (row_id,))
    conn.commit()
    return cursor.rowcount > 0


def list_rows(conn: sqlite3.Connection, table: str, **filters) -> list[dict]:
    """Read all rows of a table, optionally filtered by column = value.

    Input: table name and optional filters, e.g. list_rows(conn, "evidence", candidate_id=3).
    Output: a list of dicts (empty if nothing matches).
    """
    columns = _columns(conn, table)
    unknown = [c for c in filters if c not in columns]
    if unknown:
        raise ValueError(f"Unknown column(s) for {table}: {unknown}")
    where = " AND ".join(f"{c} = ?" for c in filters)
    sql = f"SELECT * FROM {table}" + (f" WHERE {where}" if where else "") + " ORDER BY 1"
    return [dict(r) for r in conn.execute(sql, list(filters.values()))]


def create_role(conn: sqlite3.Connection, title: str, brief=None,
                conditions=None, metrics=None) -> int:
    """Create a role. Dict inputs are stored as JSON text.

    Input: title (required) and optional brief, conditions, metrics dicts.
    Output: the new role id. Raises ValueError for an empty title.
    """
    if not title or not title.strip():
        raise ValueError("Role title must not be empty")
    return insert_row(conn, "roles", {
        "title": title.strip(),
        "brief_json": json.dumps(brief) if brief is not None else None,
        "conditions_json": json.dumps(conditions) if conditions is not None else None,
        "metrics_json": json.dumps(metrics) if metrics is not None else None,
    })


def get_role(conn: sqlite3.Connection, role_id: int) -> dict | None:
    """Read a role and turn its JSON text columns back into dicts.

    Input: role id.
    Output: a dict with brief, conditions, metrics as dicts (or None), or None if not found.
    """
    row = get_row(conn, "roles", role_id)
    if row is None:
        return None
    for column in ("brief_json", "conditions_json", "metrics_json"):
        row[column] = json.loads(row[column]) if row[column] is not None else None
    row["approved"] = bool(row["approved"])
    return row

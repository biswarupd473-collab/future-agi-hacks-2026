# audit.py
# Writes and reads the append-only audit log: who (AI agent or a person) did what, with which model,
# prompt version and input hash, and a small summary of the result.
# It exists to prove what the AI did without keeping the candidate's words: rows hold only ids,
# scores and hashes, so they can stay after a candidate deletes their data.
import hashlib
import json
import os
import re
import sqlite3

from backend.llm import PROMPTS_DIR

ACTORS = ("agent", "human")
# Values allowed inside an output summary: numbers, booleans, None, and short identifier-like strings
# (quality names, statuses, hashes). Free text such as answers or quotes does not match, so it is refused.
SAFE_TEXT = re.compile(r"^[A-Za-z0-9_.:/\-]{0,64}$")
MAX_LABEL_CHARS = 100


def hash_value(value) -> str:
    """Return a short SHA-256 hash (16 hex characters) of any JSON-able value.
    Input: a value; dicts are sorted by key so the same content always gives the same hash.
    Output: a hex string. The content cannot be read back from it.
    """
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def prompt_version(*names: str) -> str:
    """Hash of the prompt files used, so a log row shows which prompt text produced it.
    Input: prompt names without .txt, for example "score", "check".
    Output: a 12 character hash, or "unknown" if a file cannot be read.
    """
    digest = hashlib.sha256()
    for name in names:
        try:
            digest.update((PROMPTS_DIR / f"{name}.txt").read_bytes())
        except OSError:
            return "unknown"
    return digest.hexdigest()[:12]


def _check_summary(value, path: str = "output") -> None:
    """Raise ValueError if the summary contains anything but ids, numbers, flags and identifier-like text."""
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, str):
        if not SAFE_TEXT.match(value):
            raise ValueError(f"{path} holds free text; the audit log may only hold ids, scores and hashes.")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_summary(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not SAFE_TEXT.match(key):
                raise ValueError(f"{path} has a key that is not an identifier.")
            _check_summary(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} has an unsupported type.")


def record(conn: sqlite3.Connection, *, actor: str, action: str, role_id: int | None = None,
           candidate_id: int | None = None, inputs=None, output: dict | None = None,
           prompts: tuple[str, ...] = (), actor_label: str | None = None) -> int:
    """Append one row to the audit log and return its id.
    Input: actor ("agent" or "human"), action name, optional role and candidate ids, the inputs (hashed,
        never stored), a summary dict of the output, the prompt names used, and for people a label.
    Output: the new row id. The model name comes from LLM_MODEL for agent rows.
    Errors: ValueError for an unknown actor or an output summary that holds free text.
    """
    if actor not in ACTORS:
        raise ValueError(f"actor must be one of {ACTORS}.")
    summary = output or {}
    _check_summary(summary)
    row = (role_id, candidate_id, actor, (actor_label or "").strip()[:MAX_LABEL_CHARS] or None, action,
           os.environ.get("LLM_MODEL") or None if actor == "agent" else None,
           prompt_version(*prompts) if prompts else None,
           hash_value(inputs) if inputs is not None else None,
           json.dumps(summary, sort_keys=True))
    cursor = conn.execute(
        "INSERT INTO audit_log (role_id, candidate_id, actor, actor_label, action, model, prompt_version, "
        "inputs_hash, output_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", row)
    conn.commit()
    return cursor.lastrowid


def list_entries(conn: sqlite3.Connection, role_id: int, candidate_id: int | None = None,
                 limit: int = 500) -> list[dict]:
    """Read audit rows of one role, newest first, optionally for one candidate id.
    Output: dicts with output_json already parsed into "output".
    """
    sql = "SELECT * FROM audit_log WHERE role_id = ?"
    args: list = [role_id]
    if candidate_id is not None:
        sql += " AND candidate_id = ?"
        args.append(candidate_id)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(max(1, min(limit, 2000)))
    entries = []
    for row in conn.execute(sql, args):
        entry = dict(row)
        entry["output"] = json.loads(entry.pop("output_json"))
        entries.append(entry)
    return entries

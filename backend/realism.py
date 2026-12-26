# realism.py
# Three optional per-role settings that make an interview look more like the real job: a seniority level
# (how deep follow-ups go), a scenario twist (a last question that changes the situation), and reading
# material the candidate sees during the interview. They are saved inside roles.conditions_json.
# It exists so these settings are checked and read in one place; a role without them behaves exactly as before.
import json
import sqlite3
import unicodedata
from backend.intake import IntakeError
from backend.qualities import CANDIDATE_QUALITIES
from backend.redaction import redact
from db.database import get_row

SENIORITY_KEY = "seniority"
TWIST_KEY = "scenario_twist"
MATERIALS_KEY = "materials"
MUST_HAVE_KEY = "must_have_qualities"
QA_KEY = "candidate_qa"
LANGUAGE_KEY = "interview_language"
MINUTES_KEY = "interview_minutes"
RESERVED_KEYS = {SENIORITY_KEY, TWIST_KEY, MATERIALS_KEY, MUST_HAVE_KEY, QA_KEY, MINUTES_KEY, LANGUAGE_KEY}
DEFAULT_MINUTES = 30
MIN_MINUTES, MAX_MINUTES = 10, 60
SENIORITY_LEVELS = ("fresher", "junior", "senior")
MAX_TWIST_CHARS = 500
MAX_MATERIALS_CHARS = 3000

# One line for the follow-up writer. "junior" is the default depth, so it adds nothing.
SENIORITY_HINTS = {
    "fresher": "This role is open to freshers. Ask simple, concrete follow-ups about what the person has learned or tried. "
               "Do not expect years of experience.",
    "senior": "This is a senior role. Ask deeper follow-ups about trade-offs, mistakes, how they decided, and how they "
              "guided or unblocked others.",
}


def clean_seniority(raw: str) -> str:
    """Check the seniority choice. Output: "" (not set) or one of SENIORITY_LEVELS. Errors: IntakeError."""
    value = (raw or "").strip().lower()
    if value and value not in SENIORITY_LEVELS:
        raise IntakeError(f"seniority must be one of: {', '.join(SENIORITY_LEVELS)}.")
    return value


def clean_twist(raw: str) -> str:
    """Check and clean the scenario twist (one or two sentences describing a sudden change).
    Output: the text with contact details removed, or "" if blank.
    Errors: IntakeError if too long or it mentions a protected topic (it becomes a question for every candidate).
    """
    # Imported here because scorecard imports this module (circular import otherwise).
    from backend.scorecard import BANNED_TERMS
    text = (raw or "").strip()
    if len(text) > MAX_TWIST_CHARS:
        raise IntakeError(f"'scenario_twist' is too long (limit {MAX_TWIST_CHARS} characters).")
    match = BANNED_TERMS.search(text)
    if match:
        raise IntakeError(f"'scenario_twist' must not mention '{match.group(0)}' (fairness rule).")
    return redact(text, first_line_name=False).text if text else ""


def clean_materials(raw: str) -> str:
    """Check and clean the reading material shown to candidates. Output: text without contact details, or "".
    Errors: IntakeError if too long."""
    text = (raw or "").strip()
    if len(text) > MAX_MATERIALS_CHARS:
        raise IntakeError(f"'materials' is too long (limit {MAX_MATERIALS_CHARS} characters).")
    return redact(text, first_line_name=False).text if text else ""


def clean_must_have_qualities(raw: str) -> str:
    """Check the qualities the employer marked as must-haves.
    Input: a JSON list of quality keys, for example ["skill", "honesty"] (blank means none).
    Output: the keys as one comma-separated string without repeats ("" if none), the form saved in conditions_json.
    Errors: IntakeError for text that is not a JSON list or holds an unknown quality.
    """
    if not (raw or "").strip():
        return ""
    try:
        keys = json.loads(raw)
    except ValueError:
        raise IntakeError("must_have_qualities must be a JSON list of quality keys.")
    if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
        raise IntakeError("must_have_qualities must be a JSON list of quality keys.")
    unknown = [k for k in keys if k not in CANDIDATE_QUALITIES]
    if unknown:
        raise IntakeError(f"Unknown quality in must_have_qualities: {unknown[0][:40]}")
    return ",".join(dict.fromkeys(keys))


def must_have_qualities(conn: sqlite3.Connection, role_id: int) -> list[str]:
    """The role's must-have quality keys (empty list when none are set)."""
    saved = settings_for_role(conn, role_id)[MUST_HAVE_KEY]
    return [k for k in (saved or "").split(",") if k in CANDIDATE_QUALITIES]


MAX_LANGUAGE_CHARS = 30


def clean_interview_language(raw: str) -> str:
    """Check the language the employer wants the interview held in, for example "Hindi" or "Tamil".
    Output: the name with single spaces ("" means the default, English). Errors: IntakeError if it is not a plain
    language name (letters in any script, spaces and hyphens only, 2 to 30 characters). It is put into prompts, so nothing else is allowed.
    """
    value = " ".join((raw or "").split())
    if not value or value.lower() == "english":
        return ""
    if len(value) < 2 or len(value) > MAX_LANGUAGE_CHARS or not all(unicodedata.category(c)[0] in "LM" or c in " -" for c in value):
        raise IntakeError("interview_language must be a language name such as Hindi (letters only, 2 to 30 characters).")
    return value


def language_for_role(conn: sqlite3.Connection, role_id: int) -> str | None:
    """The interview language the employer chose, or None for the default (English)."""
    return settings_for_role(conn, role_id)[LANGUAGE_KEY]


def clean_candidate_qa(raw: str) -> str:
    """Whether candidates may ask about pay, hours, location and start date. Output: "1" for yes, "" for no
    (blank, "0", "false", "off" or "no"). Errors: IntakeError for any other text."""
    value = (raw or "").strip().lower()
    if value in ("", "0", "false", "off", "no"):
        return ""
    if value in ("1", "true", "on", "yes"):
        return "1"
    raise IntakeError("candidate_qa must be on or off.")


def clean_interview_minutes(raw: str) -> str:
    """Check the interview length. Output: "" (default, 30) or whole minutes from 10 to 60 as text.
    Errors: IntakeError for text that is not a whole number or is outside that range."""
    value = (raw or "").strip()
    if not value:
        return ""
    if not value.isdigit() or not MIN_MINUTES <= int(value) <= MAX_MINUTES:
        raise IntakeError(f"interview_minutes must be a whole number from {MIN_MINUTES} to {MAX_MINUTES}.")
    return str(int(value))


def minutes_for_role(conn: sqlite3.Connection, role_id: int) -> int:
    """The interview length of a role in minutes (30 unless the employer chose another)."""
    saved = settings_for_role(conn, role_id)[MINUTES_KEY]
    return int(saved) if saved and saved.isdigit() and MIN_MINUTES <= int(saved) <= MAX_MINUTES else DEFAULT_MINUTES


def candidate_qa_enabled(conn: sqlite3.Connection, role_id: int) -> bool:
    """True if the employer let candidates ask about pay, hours, location and start date."""
    return settings_for_role(conn, role_id)[QA_KEY] == "1"


def twist_question(twist: str, language: str | None = None) -> str:
    """The question every candidate gets at the end of the multitask stage.
    In English: the twist, then a fixed ask. In another interview language the employer's own words are used as they
    are (the employer writes the whole question), because the app cannot translate the fixed English ask."""
    if language:
        return twist.strip()
    return f"Update: {twist.strip()} What do you do now, and what changes in your plan?"


def add_twist(question_plan: dict[str, list[str]], twist: str, language: str | None = None) -> None:
    """Append the twist question to the MULTITASK stage, once (calling it again changes nothing). Changes the dict in place."""
    question = twist_question(twist, language)
    if question not in question_plan.get("MULTITASK", []):
        question_plan.setdefault("MULTITASK", []).append(question)


def settings_for_role(conn: sqlite3.Connection, role_id: int) -> dict:
    """Read the three settings of a role. Output: {"seniority", "scenario_twist", "materials", "must_have_qualities", "candidate_qa", "interview_minutes", "interview_language"}, each a string or None."""
    role = get_row(conn, "roles", role_id)
    conditions = json.loads(role["conditions_json"] or "{}") if role else {}
    return {key: (conditions.get(key) or None) for key in (SENIORITY_KEY, TWIST_KEY, MATERIALS_KEY, MUST_HAVE_KEY, QA_KEY, MINUTES_KEY,
                                                   LANGUAGE_KEY)}


def seniority_hint(level: str | None) -> str:
    """The extra instruction for the follow-up writer ("" for junior or not set)."""
    return SENIORITY_HINTS.get(level or "", "")

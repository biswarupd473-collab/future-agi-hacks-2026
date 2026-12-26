# adaptive.py
# Picks a follow-up question from a fixed bank, easier or harder, based on how strong the candidate's last quotes were.
# It only changes follow-up depth. The core questions are never touched, so every candidate still gets the same ones.
# It exists so follow-ups are consistent, checked for fair wording, and easy to audit. Off unless ENABLE_ADAPTIVE is set.
import json
import os
from pathlib import Path

from backend.qualities import CANDIDATE_QUALITIES
from backend.scorecard import BANNED_TERMS

BANK_PATH = Path(__file__).resolve().parent.parent / "data" / "question_bank.json"
LEVELS = ("easier", "harder")
MAX_QUESTION_CHARS = 300
STRENGTH_RANK = {"weak": 1, "medium": 2, "strong": 3}
HARDER_FROM_RANK = 2  # a medium or strong quote in the last answer means the candidate can take a deeper question


def enabled() -> bool:
    """True when ENABLE_ADAPTIVE is 1, true, yes or on."""
    return os.environ.get("ENABLE_ADAPTIVE", "").strip().lower() in ("1", "true", "yes", "on")


def validate_bank(bank: dict) -> None:
    """Raise ValueError if the bank is incomplete or unsafe.
    Every candidate quality needs at least one easier and one harder question. Ids must be unique, texts must be
    non-empty, at most 300 characters, and free of the protected-topic words that the rest of the app refuses.
    """
    seen = set()
    for quality in CANDIDATE_QUALITIES:
        for level in LEVELS:
            items = bank.get("followups", {}).get(quality, {}).get(level) or []
            if not items:
                raise ValueError(f"The question bank has no {level} follow-up for {quality}.")
            for item in items:
                text = (item.get("text") or "").strip()
                if not item.get("id") or item["id"] in seen:
                    raise ValueError(f"Missing or repeated follow-up id near: {text[:30]}")
                seen.add(item["id"])
                if not text or len(text) > MAX_QUESTION_CHARS or BANNED_TERMS.search(text):
                    raise ValueError(f"Follow-up {item['id']} is empty, too long or uses a protected topic.")


def load_bank(path: Path = BANK_PATH) -> dict:
    """Read and validate the question bank. Errors: ValueError (bad content), OSError (missing file)."""
    bank = json.loads(path.read_text(encoding="utf-8-sig"))
    validate_bank(bank)
    return bank


def choose_level(strengths: list[str], seniority: str | None = None) -> str:
    """Pick the depth from the strength of the quotes found in the candidate's last answer.
    Input: strengths such as ["weak", "strong"] (empty when no quote was found), and the role's seniority.
    Output: "harder" if the best quote is medium or strong, otherwise "easier".
    Seniority moves the line: for a "senior" role the answer is always "harder"; for a "fresher" role it is
    "harder" only after a strong quote. "junior" or not set keeps the rule above.
    """
    if seniority == "senior":
        return "harder"
    best = max((STRENGTH_RANK.get(s, 0) for s in strengths), default=0)
    needed = STRENGTH_RANK["strong"] if seniority == "fresher" else HARDER_FROM_RANK
    return "harder" if best >= needed else "easier"


def pick_followup(quality: str, strengths: list[str], asked_ids: list[str], bank: dict | None = None,
                  seniority: str | None = None) -> dict | None:
    """Choose the next follow-up for a quality that still lacks evidence.
    Input: the quality, the strengths of the last answer's quotes, ids already asked, and optionally a bank.
    Output: {"id", "level", "text"}, or None when nothing unused is left (the caller then uses its normal follow-up).
    The first unused question of the wanted depth is taken, so the same situation always gives the same question.
    If that depth is used up, the other depth is tried. A broken or missing bank also gives None.
    """
    try:
        bank = bank or load_bank()
    except (OSError, ValueError):
        return None
    wanted = choose_level(strengths, seniority)
    for level in (wanted, "harder" if wanted == "easier" else "easier"):
        for item in bank["followups"].get(quality, {}).get(level, []):
            if item["id"] not in asked_ids:
                return {"id": item["id"], "level": level, "text": item["text"].strip()}
    return None

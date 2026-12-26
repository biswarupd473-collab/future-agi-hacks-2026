# candidate_qa.py
# Answers a candidate's questions about pay, hours, location and start date, using only what the employer typed
# into the intake. It is a fixed lookup in code (no LLM), so it can never invent a figure or promise.
# It exists so candidates are not left guessing, and anything not covered gets an honest "I don't know".
import json
import re
import sqlite3
from db.database import get_row

MAX_QUESTION_CHARS = 300
UNKNOWN = "I don't know. Please ask the employer."

# topic -> (intake field, words that signal the topic, sentence template). Word lists are matched as whole words.
TOPICS = {
    "pay": ("pay_range", r"pay|paid|salary|salaries|stipend|wage|wages|compensation|ctc|money|earn|earning|earnings",
            "The pay range given by the employer is: {value}."),
    "hours": ("hours", r"hours?|schedule|shifts?|timings?|full[- ]time|part[- ]time|per week|a week|weekly",
              "The hours given by the employer are: {value}."),
    "location": ("location", r"where|location|remote|office|onsite|on-site|on site|city|work from home|wfh|relocate|relocation",
                 "The location given by the employer is: {value}."),
    "start": ("start_date", r"start|starting|join|joining|begin|beginning",
              "The start date given by the employer is: {value}."),
}
_PATTERNS = {topic: re.compile(r"(?<!\w)(?:" + words + r")(?!\w)", re.IGNORECASE) for topic, (_, words, _) in TOPICS.items()}


class QAError(Exception):
    """A question that cannot be answered at all (empty or too long). The message is safe to show."""


def topics_in(question: str) -> list[str]:
    """The topics (pay, hours, location, start) that the question mentions, in a fixed order."""
    return [topic for topic, pattern in _PATTERNS.items() if pattern.search(question)]


def answer(conn: sqlite3.Connection, role_id: int, question: str) -> dict:
    """Answer one question from the employer's intake.
    Input: role id and the candidate's question (1 to 300 characters).
    Output: {"answer": text, "topics": [matched topics], "known": True if at least one fact was given}.
    A topic the employer left blank, or a question about anything else, gets "I don't know. Please ask the employer."
    Errors: QAError for an empty or over-long question.
    """
    text = (question or "").strip()
    if not text:
        raise QAError("Please type a question.")
    if len(text) > MAX_QUESTION_CHARS:
        raise QAError(f"Please keep your question under {MAX_QUESTION_CHARS} characters.")
    role = get_row(conn, "roles", role_id)
    conditions = json.loads(role["conditions_json"] or "{}") if role else {}
    matched = topics_in(text)
    lines = []
    for topic in matched:
        field, _, template = TOPICS[topic]
        value = str(conditions.get(field) or "").strip()
        if value:
            lines.append(template.format(value=value))
    if not lines:
        return {"answer": UNKNOWN, "topics": matched, "known": False}
    # A topic we matched but could not fill is said plainly, so a half answer is never mistaken for a full one.
    missing = len(matched) - len(lines)
    if missing:
        lines.append("For anything else you asked, I don't know. Please ask the employer.")
    return {"answer": " ".join(lines), "topics": matched, "known": True}

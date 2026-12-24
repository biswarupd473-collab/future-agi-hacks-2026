# demo.py
# A fixed demo role (a college club social media helper) with an already approved brief and scorecard.
# It exists so the demo and the evals never depend on what an LLM writes on a given day,
# and every candidate in a run gets exactly the same questions.

import sqlite3

from backend import scorecard
from backend.scorecard import GeneratedPlan
from backend.qualities import QUALITIES
from db.database import create_role, insert_row

DEMO_TITLE = "College club social media helper"

DEMO_CONDITIONS = {
    "work_description": "Post on the club Instagram 4 times a week, reply to messages, and help at club events.",
    "hours": "8 hours per week, flexible", "location": "Remote, with events on campus",
    "pay_range": "Unpaid, with a certificate", "must_haves": "Good written English, reliable",
    "deal_breakers": "", "start_date": "",
}
DEMO_WEIGHTS = {"clear_need": 10, "skill": 25, "experience": 10, "honesty": 15,
                "mindset": 10, "multitasking": 10, "calm": 10, "communication": 5, "collaboration": 5}

DEMO_PLAN = {
    "brief": {
        "summary": "A remote, unpaid role helping a college club run its Instagram and support its events.",
        "responsibilities": ["Post on Instagram 4 times a week", "Reply to messages within 24 hours",
                             "Help at club events on campus"],
        "must_haves": ["Good written English", "Reliability"],
        "nice_to_haves": ["Canva or similar design tools"],
        "deal_breakers": [],
        "unknowns": ["What kinds of events does the club run?", "Is there a start date?"],
    },
    "good_evidence": {
        "clear_need": ["The employer approved the brief and scorecard"],
        "skill": ["A clear, correct caption with a call to action", "Names tools used and how",
                  "Describes real posts or events they produced"],
        "experience": ["Has run a page, club or event before, with numbers or results",
                       "Describes what they learned and applied"],
        "honesty": ["Specific details that stay consistent across answers", "Admits limits or mistakes"],
        "mindset": ["Takes ownership of problems", "Accepts feedback and changes something",
                    "Shows steps taken to learn"],
        "multitasking": ["Orders tasks by deadline and impact and explains why",
                         "Mentions asking for help or telling others early"],
        "calm": ["Stays steady when criticised or rushed", "Is honest about what cannot be done in time"],
        "communication": ["Answers are clear, organised and easy to follow",
                          "Explains a plan in simple steps"],
        "collaboration": ["Mentions working with mentors, teammates or members",
                          "Shares credit or asks others for help early"],
    },
    "question_plan": {
        "BACKGROUND": [
            "Tell me about any experience you have with social media, a club or an event page. What exactly did you do?",
            "How would you fit about 8 hours of work per week around your other commitments?"],
        "SKILL_TASK": [
            "Write a short Instagram caption (under 50 words) announcing a club event this Friday evening. "
            "Include a call to action."],
        "CONSISTENCY": [
            "Which project or post are you proudest of, and what exactly was your part in it?",
            "How do you keep track of posting schedules and replies so that nothing is missed?"],
        "SITUATIONS": [
            "A follower leaves a rude comment under one of your posts. What do you do?",
            "Your mentor tells you your last post was poor quality. How do you react?"],
        "MULTITASK": [
            "It is Thursday afternoon. You need to (1) design a poster in Canva for tomorrow's event, "
            "(2) reply to 5 pending messages, and (3) write tonight's caption. In what order do you do "
            "them, and why?"],
    },
}


def create_demo_role(conn: sqlite3.Connection) -> int:
    """Create the demo role with its files, brief and scorecard, and approve it. Returns the role id."""
    role_id = create_role(
        conn, DEMO_TITLE, conditions=DEMO_CONDITIONS,
        metrics={"success_measures": "4 posts a week, replies within 24 hours", "weights": DEMO_WEIGHTS})
    insert_row(conn, "role_files", {"role_id": role_id, "type": "text", "path": None,
                                    "extracted_text": "We use Canva for posters. Events happen on Fridays."})
    plan = GeneratedPlan.model_validate(DEMO_PLAN)
    card = scorecard.build_scorecard(plan, scorecard.normalize_weights(DEMO_WEIGHTS))
    scorecard.save_plan(conn, role_id, plan.brief, card)
    scorecard.approve(conn, role_id)
    return role_id


# Used by tests: the planned questions in the order they are asked.
def planned_questions() -> list[str]:
    return [q for state in ("BACKGROUND", "SKILL_TASK", "CONSISTENCY", "SITUATIONS", "MULTITASK")
            for q in DEMO_PLAN["question_plan"][state]]


assert set(DEMO_PLAN["good_evidence"]) == set(QUALITIES)

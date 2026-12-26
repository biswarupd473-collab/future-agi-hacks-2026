# scorecard.py
# Builds and stores the ROLE BRIEF and SCORECARD from an intake, and checks them for fairness.
# It exists so generation, validation, saving and approval live in one place, away from the routes.

import json
import re
import sqlite3

from pydantic import BaseModel, field_validator, model_validator

from backend import realism
from backend.llm import call_llm_json, load_prompt
from backend.qualities import QUALITIES
from backend.tracing import traced_step
from db.database import get_row, insert_row, list_rows, update_row

# The interview stages that need questions or tasks (MASTER_PLAN.txt section 4.3).
PLAN_STATES = ["BACKGROUND", "SKILL_TASK", "CONSISTENCY", "SITUATIONS", "MULTITASK"]

MAX_INTAKE_TEXT_CHARS = 20000
# A real run took about 28 seconds, so the default 30 seconds is too tight for this call.
GENERATION_TIMEOUT_SECONDS = 120

# Words that must never appear in questions or evidence lists (fairness rules, section 3.5).
BANNED_TERMS = re.compile(
    r"\b(age|how old|gender|sex|male|female|religion|religious|married|marital|pregnan\w*|"
    r"family|children|kids|caste|ethnic\w*|race|nationality|photo|college name|"
    r"which college|which university|university name)\b", re.IGNORECASE)


class ScorecardError(Exception):
    """A problem with the brief or scorecard. The message is safe to show to the user."""


def _clean_lines(items: list[str]) -> list[str]:
    """Trim items and drop empty ones."""
    return [item.strip() for item in items if item.strip()]


def _check_fair(items: list[str], where: str) -> None:
    """Raise ValueError if any item mentions a protected topic."""
    for item in items:
        match = BANNED_TERMS.search(item)
        if match:
            raise ValueError(f"{where} must not mention '{match.group(0)}' (fairness rule): {item[:80]}")


class RoleBrief(BaseModel):
    """The role brief in plain language. 'unknowns' lists what the employer still has to answer."""
    summary: str
    responsibilities: list[str] = []
    must_haves: list[str] = []
    nice_to_haves: list[str] = []
    deal_breakers: list[str] = []
    unknowns: list[str] = []

    @field_validator("summary")
    @classmethod
    def summary_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("summary must not be empty")
        return value.strip()

    @field_validator("responsibilities", "must_haves", "nice_to_haves", "deal_breakers", "unknowns")
    @classmethod
    def clean_lists(cls, value: list[str]) -> list[str]:
        return _clean_lines(value)


class QualityCard(BaseModel):
    """One quality: its display name and what good evidence looks like for this job."""
    name: str
    good_evidence: list[str]

    @field_validator("good_evidence")
    @classmethod
    def evidence_list_ok(cls, value: list[str]) -> list[str]:
        value = _clean_lines(value)
        if not value:
            raise ValueError("good_evidence needs at least one item")
        _check_fair(value, "good_evidence")
        return value


class Scorecard(BaseModel):
    """All known qualities with weights (percent, sum 100) and the question plan per interview stage."""
    qualities: dict[str, QualityCard]
    weights: dict[str, float]
    question_plan: dict[str, list[str]]

    @model_validator(mode="after")
    def check_whole_card(self):
        if set(self.qualities) != set(QUALITIES):
            raise ValueError(f"qualities must contain exactly the {len(QUALITIES)} known qualities")
        if set(self.weights) != set(QUALITIES):
            raise ValueError(f"weights must contain exactly the {len(QUALITIES)} known qualities")
        if any(w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("weights must not be negative and must not all be zero")
        if set(self.question_plan) != set(PLAN_STATES):
            raise ValueError(f"question_plan must contain exactly: {PLAN_STATES}")
        for state, questions in self.question_plan.items():
            self.question_plan[state] = _clean_lines(questions)
            if not self.question_plan[state]:
                raise ValueError(f"question_plan.{state} needs at least one question")
            _check_fair(self.question_plan[state], f"question_plan.{state}")
        return self


class GeneratedPlan(BaseModel):
    """What the LLM returns. Weights are not included: they come from the employer's metrics."""
    brief: RoleBrief
    good_evidence: dict[str, list[str]]
    question_plan: dict[str, list[str]]


def normalize_weights(raw: dict[str, int]) -> dict[str, float]:
    """Turn the employer's 0-100 importance numbers into percentages that sum to 100.

    Input: dict of quality -> number. Every candidate quality is needed. "clear_need" is optional and
        counts as 0, because the employer's approval covers it and the intake form does not ask for it.
    Output: dict of quality -> percent, rounded to 2 decimals.
    Errors: ScorecardError if a quality is missing or all numbers are zero.
    """
    raw = {"clear_need": 0, **raw}
    if set(raw) != set(QUALITIES):
        raise ScorecardError("Weights are missing for some qualities. Fill them in on the intake form.")
    total = sum(raw.values())
    if total <= 0:
        raise ScorecardError("All weights are zero. At least one quality must matter.")
    return {key: round(value * 100 / total, 2) for key, value in raw.items()}


def build_scorecard(plan: GeneratedPlan, weights: dict[str, float]) -> Scorecard:
    """Combine the LLM's plan with the employer's weights into a validated Scorecard."""
    return Scorecard(
        qualities={key: QualityCard(name=name, good_evidence=plan.good_evidence.get(key, []))
                   for key, name in QUALITIES.items()},
        weights=weights,
        question_plan=plan.question_plan)


def _intake_for_prompt(conn: sqlite3.Connection, role: dict) -> str:
    """Collect the intake (title, conditions, metrics, file texts) as JSON text for the LLM."""
    files = [f["extracted_text"] or "" for f in list_rows(conn, "role_files", role_id=role["id"])]
    intake = {
        "title": role["title"],
        "conditions": json.loads(role["conditions_json"] or "{}"),
        "success_measures": json.loads(role["metrics_json"] or "{}").get("success_measures", ""),
        "text_from_uploaded_files": files,
    }
    # Cap the size so a huge upload cannot make the call too big or too costly.
    return json.dumps(intake, ensure_ascii=False)[:MAX_INTAKE_TEXT_CHARS]


def generate_for_role(conn: sqlite3.Connection, role_id: int) -> tuple[RoleBrief, Scorecard]:
    """Ask the LLM for a brief and scorecard for a role, then save them (approval is reset).

    Input: connection and role id.
    Output: (brief, scorecard).
    Errors: ScorecardError for a missing role or weights; LLMError if the LLM fails.
    """
    role = get_row(conn, "roles", role_id)
    if role is None:
        raise ScorecardError("Role not found.")
    metrics = json.loads(role["metrics_json"] or "{}")
    weights = normalize_weights(metrics.get("weights", {}))

    settings = realism.settings_for_role(conn, role_id)
    twist = settings[realism.TWIST_KEY]
    with traced_step("generate_brief", role_id=role_id):
        plan = call_llm_json(
            load_prompt("generate_brief"),
            [{"role": "user", "content": _intake_for_prompt(conn, role)}],
            GeneratedPlan, timeout=GENERATION_TIMEOUT_SECONDS)
    if twist:
        # Added by the app, not the model, so every candidate gets exactly the employer's wording.
        realism.add_twist(plan.question_plan, twist, settings[realism.LANGUAGE_KEY])
    try:
        scorecard = build_scorecard(plan, weights)
    except ValueError as error:
        raise ScorecardError(f"The generated scorecard failed the checks: {error}")
    save_plan(conn, role_id, plan.brief, scorecard)
    return plan.brief, scorecard


def save_plan(conn: sqlite3.Connection, role_id: int, brief: RoleBrief, scorecard: Scorecard) -> None:
    """Store the brief and scorecard and set the role back to NOT approved.

    Any change needs a new human approval, so approval is always cleared here.
    """
    update_row(conn, "roles", role_id, {"brief_json": brief.model_dump_json(), "approved": 0})
    values = {
        "qualities_json": json.dumps({k: v.model_dump() for k, v in scorecard.qualities.items()}),
        "weights_json": json.dumps(scorecard.weights),
        "question_plan_json": json.dumps(scorecard.question_plan),
    }
    existing = list_rows(conn, "scorecards", role_id=role_id)
    if existing:
        update_row(conn, "scorecards", existing[0]["id"], values)
    else:
        insert_row(conn, "scorecards", {"role_id": role_id, **values})


def load_plan(conn: sqlite3.Connection, role_id: int) -> dict | None:
    """Read the saved brief, scorecard and approval flag of a role.

    Output: {"role_id", "title", "approved", "brief", "scorecard"}, or None if the role
    does not exist. brief and scorecard are None until they are generated.
    """
    role = get_row(conn, "roles", role_id)
    if role is None:
        return None
    cards = list_rows(conn, "scorecards", role_id=role_id)
    scorecard = None
    if cards:
        # Roles saved before a quality was added lack it. Fill it in (no evidence list, weight 0) so the
        # interview and scoring code never hit a missing key; editing such a role needs good evidence typed in.
        saved_qualities = json.loads(cards[0]["qualities_json"])
        saved_weights = json.loads(cards[0]["weights_json"])
        scorecard = {
            "qualities": {key: saved_qualities.get(key, {"name": name, "good_evidence": []})
                          for key, name in QUALITIES.items()},
            "weights": {key: saved_weights.get(key, 0) for key in QUALITIES},
            "question_plan": json.loads(cards[0]["question_plan_json"]),
        }
    return {
        "role_id": role_id, "title": role["title"], "approved": bool(role["approved"]),
        "brief": json.loads(role["brief_json"]) if role["brief_json"] else None,
        "scorecard": scorecard,
    }


def approve(conn: sqlite3.Connection, role_id: int) -> None:
    """Mark a role approved by the human employer.

    Errors: ScorecardError if the role is missing or has no brief and scorecard yet.
    """
    plan = load_plan(conn, role_id)
    if plan is None:
        raise ScorecardError("Role not found.")
    if plan["brief"] is None or plan["scorecard"] is None:
        raise ScorecardError("There is no brief and scorecard to approve yet. Generate them first.")
    update_row(conn, "roles", role_id, {"approved": 1})

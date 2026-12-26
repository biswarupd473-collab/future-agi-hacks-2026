# voluntary.py
# Stores the optional self-reported details a candidate may add after the interview: age band and gender, and
# height and weight only when the employer stated a physical requirement for the role.
# It exists so the fairness report can compare groups, while nothing here reaches scoring, review, messages
# or the employer's candidate page (age band and gender are only ever counted in group totals).
import sqlite3

from db.database import get_row, insert_row, list_rows

AGE_BANDS = ["under_25", "25_34", "35_44", "45_54", "55_plus"]
GENDERS = ["woman", "man", "non_binary"]
SKIP_VALUE = "prefer_not_to_say"
LABELS = {"under_25": "Under 25", "25_34": "25 to 34", "35_44": "35 to 44", "45_54": "45 to 54", "55_plus": "55 or older",
          "woman": "Woman", "man": "Man", "non_binary": "Non-binary", SKIP_VALUE: "Prefer not to say"}
HEIGHT_RANGE_CM = (100.0, 250.0)
WEIGHT_RANGE_KG = (25.0, 300.0)
MAX_NOTE_CHARS = 500


class VoluntaryError(Exception):
    """The submitted details are not valid. The message is safe to show to the candidate."""


def options(role: dict | None) -> dict:
    """What the candidate page may offer.
    Input: the role row (or None).
    Output: {"age_bands": [{value,label}], "genders": [{value,label}], "physical_requirement": "" or the employer's text}.
    Height and weight are offered only when the role has a physical requirement.
    """
    def entries(values):
        return [{"value": v, "label": LABELS[v]} for v in [*values, SKIP_VALUE]]
    return {"age_bands": entries(AGE_BANDS), "genders": entries(GENDERS),
            "physical_requirement": (role or {}).get("physical_requirement") or ""}


def _choice(value, allowed: list[str], name: str) -> str | None:
    """None for a blank or "prefer not to say" answer, the value if it is allowed, else VoluntaryError."""
    if value in (None, "", SKIP_VALUE):
        return None
    if value not in allowed:
        raise VoluntaryError(f"{name} is not one of the offered choices.")
    return value


def _number(value, low_high: tuple[float, float], name: str) -> float | None:
    """None for blank, a float inside the range, else VoluntaryError."""
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise VoluntaryError(f"{name} must be a number.")
    if not low_high[0] <= number <= low_high[1]:
        raise VoluntaryError(f"{name} must be between {low_high[0]:g} and {low_high[1]:g}.")
    return number


def save(conn: sqlite3.Connection, candidate_id: int, age_band=None, gender=None, height_cm=None, weight_kg=None) -> dict:
    """Save (or replace) a candidate's voluntary details.
    Input: candidate id and any of the four fields; blank or "prefer_not_to_say" means "not given".
    Output: {"saved": True, "fields_given": n}. Errors: VoluntaryError for values outside the offered choices or ranges,
    or for height/weight when the role has no physical requirement (those fields are never collected otherwise).
    Candidates who are not finished yet cannot submit, so the answers cannot influence the interview.
    """
    candidate = get_row(conn, "candidates", candidate_id)
    if candidate is None or candidate["status"] == "in_progress":
        raise VoluntaryError("You can add these optional details after you finish the interview.")
    role = get_row(conn, "roles", candidate["role_id"])
    wants_physical = bool((role or {}).get("physical_requirement"))
    if not wants_physical and (height_cm not in (None, "") or weight_kg not in (None, "")):
        raise VoluntaryError("This role does not ask for height or weight.")
    values = {"age_band": _choice(age_band, AGE_BANDS, "Age band"), "gender": _choice(gender, GENDERS, "Gender"),
              "height_cm": _number(height_cm, HEIGHT_RANGE_CM, "Height"),
              "weight_kg": _number(weight_kg, WEIGHT_RANGE_KG, "Weight")}
    conn.execute("DELETE FROM voluntary_profiles WHERE candidate_id = ?", (candidate_id,))
    insert_row(conn, "voluntary_profiles", {"candidate_id": candidate_id, **values})
    return {"saved": True, "fields_given": sum(v is not None for v in values.values())}


def get(conn: sqlite3.Connection, candidate_id: int) -> dict | None:
    """The stored details of a candidate, or None."""
    rows = list_rows(conn, "voluntary_profiles", candidate_id=candidate_id)
    return rows[0] if rows else None

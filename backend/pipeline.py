# pipeline.py
# What happens after an interview ends: consistency check, then scoring and checking.
# It exists so one function runs the whole "interview -> flags -> scores" chain, and one trace shows it.

import logging
import sqlite3

from backend import consistency, review, scoring
from backend.llm import LLMError
from backend.tracing import traced_step
from db.database import update_row

logger = logging.getLogger(__name__)


def run_for_candidate(conn: sqlite3.Connection, candidate_id: int) -> str:
    """Run consistency checks and scoring for one candidate.

    Output: the candidate's new status: "scored", or "needs_rescore" if scoring failed
    (the employer can press Rescore; earlier scores are kept). A failed consistency check does not
    stop scoring, because flags never change a score.
    """
    with traced_step("process_candidate", candidate_id=candidate_id):
        update_row(conn, "candidates", candidate_id, {"status": "scoring"})
        try:
            consistency.run_consistency(conn, candidate_id)
        except LLMError:
            logger.warning("Consistency check failed for candidate %s; scoring continues.", candidate_id)
        try:
            scoring.score_candidate(conn, candidate_id)
        except LLMError:
            logger.warning("Scoring failed for candidate %s.", candidate_id)
            update_row(conn, "candidates", candidate_id, {"status": "needs_rescore"})
            return "needs_rescore"
        review.evaluate(conn, candidate_id)  # queues the candidate for a person when needed; never rejects
        update_row(conn, "candidates", candidate_id, {"status": "scored"})
        return "scored"

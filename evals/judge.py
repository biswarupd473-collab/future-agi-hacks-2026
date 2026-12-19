# judge.py
# Scores how faithful each score reason is to its evidence quotes (a hallucination check).
# Uses Future AGI's ai-evaluation evaluate("faithfulness") when that package can be imported;
# otherwise a local LLM judge with the same question. The result says which engine was used.
# It exists because the evals must show whether the agent's explanations match the evidence.

import json

from pydantic import BaseModel

from backend.llm import call_llm_json, load_prompt


class JudgeReply(BaseModel):
    """What the local judge returns."""
    faithfulness: float
    unsupported_claims: list[str] = []


def _future_agi(reason: str, quotes: list[str]) -> dict | None:
    """Try Future AGI's evaluate(). Returns None if the package is missing or fails (the local judge is used)."""
    try:
        from fi.evals import evaluate
        result = evaluate("faithfulness", output=reason, context="\n".join(quotes))
        score = float(result.score)
        return {"engine": "ai-evaluation", "faithfulness": min(1.0, max(0.0, score)),
                "unsupported_claims": [], "hallucinated": not bool(getattr(result, "passed", score >= 0.7))}
    except Exception:
        # ImportError (not installed on this Python) or any API failure: fall back to the local judge.
        return None


def judge_reason(reason: str, quotes: list[str], threshold: float = 0.7) -> dict:
    """Judge one reason against its quotes.

    Output: {"engine", "faithfulness" (0-1), "unsupported_claims", "hallucinated" (True if any claim is
    unsupported or faithfulness is below the threshold)}.
    """
    remote = _future_agi(reason, quotes)
    if remote is not None:
        return remote
    reply = call_llm_json(load_prompt("judge_faithfulness"),
                          [{"role": "user", "content": json.dumps({"reason": reason, "evidence": quotes},
                                                                  ensure_ascii=False)}],
                          JudgeReply, timeout=90)
    score = min(1.0, max(0.0, reply.faithfulness))
    return {"engine": "local-llm-judge", "faithfulness": score, "unsupported_claims": reply.unsupported_claims,
            "hallucinated": bool(reply.unsupported_claims) or score < threshold}

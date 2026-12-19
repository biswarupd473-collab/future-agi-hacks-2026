# tracing.py
# Optional Future AGI tracing (traceAI). When FI_API_KEY and FI_SECRET_KEY are set, every LLM call
# is recorded, and traced_step() groups calls into named steps of one run.
# It exists so tracing is switched on from day one but can never break the app or the tests.

import logging
import os
from contextlib import contextmanager

from backend.llm import load_env_file

logger = logging.getLogger(__name__)

DEFAULT_PROJECT_NAME = "ai-hiring-agent"

# The active tracer provider, or None when tracing is off.
_provider = None


def _build_provider():
    """Register the Future AGI tracer provider and instrument the openai package.

    Output: the provider. Imports sit inside so the app still starts if the packages are missing.
    """
    from fi_instrumentation import register
    from fi_instrumentation.fi_types import ProjectType
    from traceai_openai import OpenAIInstrumentor

    provider = register(
        project_name=os.environ.get("FI_PROJECT_NAME", DEFAULT_PROJECT_NAME),
        project_type=ProjectType.OBSERVE)
    OpenAIInstrumentor().instrument(tracer_provider=provider)
    return provider


def setup_tracing():
    """Turn tracing on if both Future AGI keys are set. Safe to call more than once.

    Output: the provider, or None when tracing is off (keys missing, FI_TRACING=off, or setup failed).
    A failure is logged but never raised, because a broken tracer must not stop an interview.
    """
    global _provider
    if _provider is not None:
        return _provider
    load_env_file()
    if os.environ.get("FI_TRACING", "on").lower() == "off":
        return None
    if not (os.environ.get("FI_API_KEY") and os.environ.get("FI_SECRET_KEY")):
        logger.info("Tracing is off: FI_API_KEY and FI_SECRET_KEY are not both set.")
        return None
    try:
        _provider = _build_provider()
    except Exception:
        # Any tracing problem (missing package, bad key format, network) must not break the app.
        logger.warning("Tracing could not start; continuing without it.", exc_info=True)
        return None
    return _provider


def shutdown_tracing() -> None:
    """Send any waiting spans and stop tracing. Call before the process exits."""
    global _provider
    if _provider is not None:
        try:
            _provider.shutdown()
        except Exception:
            logger.warning("Tracing shutdown failed.", exc_info=True)
        _provider = None


@contextmanager
def traced_step(name: str, **attributes):
    """Group everything inside the block into one named step of the trace.

    Input: a step name like "generate_brief" and simple attributes (numbers, short text).
    Output: yields the span, or None when tracing is off, so callers can ignore it.
    Do not put secrets or candidate personal data in attributes; traces leave this machine.
    """
    if _provider is None:
        yield None
        return
    tracer = _provider.get_tracer("ai-hiring-agent")
    with tracer.start_as_current_span(name) as span:
        for key, value in attributes.items():
            span.set_attribute(key, value)
        yield span

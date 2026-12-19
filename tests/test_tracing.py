# test_tracing.py
# Tests backend/tracing.py: off without keys, on with keys, never crashes, and step spans work.
# No Future AGI account is needed; the real tracer is replaced by fakes or an in-memory exporter.

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from backend import tracing


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Start every test with tracing off, no keys, and no .env file being read."""
    monkeypatch.setattr(tracing, "_provider", None)
    monkeypatch.setattr(tracing, "load_env_file", lambda *a, **k: None)
    for name in ("FI_API_KEY", "FI_SECRET_KEY", "FI_TRACING"):
        monkeypatch.delenv(name, raising=False)


def test_tracing_stays_off_without_keys(monkeypatch):
    monkeypatch.setattr(tracing, "_build_provider", lambda: pytest.fail("must not start"))
    assert tracing.setup_tracing() is None


def test_tracing_stays_off_with_only_one_key(monkeypatch):
    monkeypatch.setenv("FI_API_KEY", "a")
    monkeypatch.setattr(tracing, "_build_provider", lambda: pytest.fail("must not start"))
    assert tracing.setup_tracing() is None


def test_tracing_can_be_switched_off_by_setting(monkeypatch):
    monkeypatch.setenv("FI_API_KEY", "a")
    monkeypatch.setenv("FI_SECRET_KEY", "b")
    monkeypatch.setenv("FI_TRACING", "off")
    monkeypatch.setattr(tracing, "_build_provider", lambda: pytest.fail("must not start"))
    assert tracing.setup_tracing() is None


def test_tracing_starts_with_both_keys_and_only_once(monkeypatch):
    monkeypatch.setenv("FI_API_KEY", "a")
    monkeypatch.setenv("FI_SECRET_KEY", "b")
    calls = []
    fake = object()
    monkeypatch.setattr(tracing, "_build_provider", lambda: calls.append(1) or fake)
    assert tracing.setup_tracing() is fake
    assert tracing.setup_tracing() is fake
    assert len(calls) == 1


def test_setup_failure_does_not_crash_the_app(monkeypatch):
    monkeypatch.setenv("FI_API_KEY", "a")
    monkeypatch.setenv("FI_SECRET_KEY", "b")

    def broken():
        raise RuntimeError("network down")

    monkeypatch.setattr(tracing, "_build_provider", broken)
    assert tracing.setup_tracing() is None


def test_traced_step_is_a_no_op_when_tracing_is_off():
    with tracing.traced_step("anything", role_id=1) as span:
        assert span is None


def test_traced_step_records_a_span_with_attributes_and_nesting(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_provider", provider)
    with tracing.traced_step("outer", role_id=7):
        with tracing.traced_step("inner"):
            pass
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["outer"].attributes["role_id"] == 7
    assert spans["inner"].parent.span_id == spans["outer"].context.span_id


def test_shutdown_flushes_and_clears_provider(monkeypatch):
    class Fake:
        stopped = False

        def shutdown(self):
            self.stopped = True

    fake = Fake()
    monkeypatch.setattr(tracing, "_provider", fake)
    tracing.shutdown_tracing()
    assert fake.stopped and tracing._provider is None
    tracing.shutdown_tracing()  # calling again is harmless


def test_shutdown_error_is_swallowed(monkeypatch):
    class Broken:
        def shutdown(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(tracing, "_provider", Broken())
    tracing.shutdown_tracing()
    assert tracing._provider is None

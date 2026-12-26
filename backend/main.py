# main.py
# Entry point of the FastAPI backend for the AI Hiring Agent.
# It exists so the whole app starts from one place; routers and pages are attached here.

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.demo_mode import prepare_demo_database

from backend.llm import load_env_file
from backend.routes_calibration import router as calibration_router
from backend.routes_employer import router as employer_router
from backend.routes_interview import router as interview_router
from backend.routes_messages import router as messages_router
from backend.routes_report import router as report_router
from backend.tracing import setup_tracing, shutdown_tracing

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start tracing when the server starts (only if Future AGI keys are set) and flush it on exit."""
    load_env_file()  # makes EMPLOYER_TOKEN and other settings from .env visible to the app
    if prepare_demo_database():
        logger.info("Demo mode: started from demo/demo.db.")
    setup_tracing()
    yield
    shutdown_tracing()


app = FastAPI(title="AI Hiring Agent", lifespan=lifespan)
app.include_router(employer_router)
app.include_router(interview_router)
app.include_router(report_router)
app.include_router(messages_router)
app.include_router(calibration_router)


@app.exception_handler(Exception)
async def unhandled_error(request: Request, error: Exception) -> JSONResponse:
    """Last safety net: log the real error, but show only a friendly message (no stack trace or details)."""
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Something went wrong on our side. Anything you already sent is saved. "
                                  "Please try again in a moment."}, status_code=500)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    """Send the bare server address to the home page, so the public link does not show "Not Found".

    Input: none.
    Output: a redirect to /app/index.html.
    """
    return RedirectResponse("/app/index.html")


@app.get("/health")
def health() -> dict:
    """Report that the server is running.

    Input: none.
    Output: {"status": "ok"}, used to check the app started correctly.
    """
    return {"status": "ok"}


# Simple HTML/JS pages, e.g. http://127.0.0.1:8000/app/intake.html.
# Mounted last so it never hides an API route.
app.mount("/app", StaticFiles(directory=Path(__file__).resolve().parent.parent / "frontend", html=True),
          name="frontend")

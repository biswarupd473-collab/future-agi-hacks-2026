# main.py
# Entry point of the FastAPI backend for the AI Hiring Agent.
# It exists so the whole app starts from one place; routers and pages are attached here.

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.routes_employer import router as employer_router
from backend.routes_interview import router as interview_router

app = FastAPI(title="AI Hiring Agent")
app.include_router(employer_router)
app.include_router(interview_router)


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

"""FastAPI server for the Patient Triage environment."""

import logging
import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from server.models import ResetResult, StepResult, TriageAction
from server.patient_triage_environment import PatientTriageEnv

logger = logging.getLogger(__name__)

# Module-level singleton
env = PatientTriageEnv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    print("PatientTriageEnv ready")
    logger.info("PatientTriageEnv ready")
    yield


app = FastAPI(
    title="Patient Triage Environment",
    description="OpenEnv medical patient triage environment",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware — allow all origins (needed for HuggingFace Spaces)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResetRequest(BaseModel):
    task: str = "easy"


@app.post("/reset")
async def reset(body: Optional[ResetRequest] = None) -> ResetResult:
    """Reset the environment with a new scenario."""
    task = body.task if body else "easy"
    result = env.reset(task=task)
    return result


@app.post("/step")
async def step(action: TriageAction) -> StepResult:
    """Submit triage decisions and receive graded results."""
    result = env.step(action=action)
    return result


@app.get("/actions")
async def actions() -> dict:
    """Return available triage priority levels."""
    return {"actions": env.action_space()}


@app.get("/state")
async def state() -> dict:
    """Return current environment state."""
    return env.state()


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}

def main():
    """Main entry point for starting the server."""
    import os
    port = int(os.getenv("PORT", 7860))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port)

if __name__ == "__main__":
    main()

"""
server/app.py — FastAPI server for the SOC Triage OpenEnv.

Routes are wired manually so there is no dependency on internal
openenv-core routing helpers (e.g. env.mount) that may change between
package versions.  All required OpenEnv endpoints are registered here:
  POST /reset   — start a new episode
  POST /step    — advance one step
  GET  /state   — full episode state
  GET  /tasks   — available scenarios
  GET  /health  — health check
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from soc_environment import SocTriageEnvironment

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("soc_app")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SOC Triage Environment",
    description=(
        "OpenEnv for training AI agents on Security Operations Center (SOC) "
        "alert triage — classification, correlation, risk scoring, and response "
        "recommendation across three difficulty levels using MITRE ATT&CK scenarios."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — must be open for HF Spaces judging infrastructure
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global exception handler — always JSON, never HTML
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.error(
        "unhandled_exception",
        extra={"path": str(request.url), "error": str(exc), "type": type(exc).__name__},
    )
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "type": type(exc).__name__},
    )

# ---------------------------------------------------------------------------
# Environment Singleton
# ---------------------------------------------------------------------------
path_in_parent = Path(__file__).parent / "scenarios"
path_one_level_up = Path(__file__).parent.parent / "scenarios"
SCENARIOS_DIR = path_in_parent if path_in_parent.exists() else path_one_level_up

env = SocTriageEnvironment(scenarios_dir=SCENARIOS_DIR)

log.info(
    "server_ready",
    extra={"scenarios_dir": str(SCENARIOS_DIR), "scenarios_loaded": len(env._scenarios)},
)

# ---------------------------------------------------------------------------
# OpenEnv-required endpoints wired manually
# ---------------------------------------------------------------------------

@app.post("/reset")
async def reset(request: Request):
    """Reset the environment and return the initial observation."""
    body: dict = {}
    try:
        body = await request.json()
    except Exception:
        pass
    scenario_id = body.get("scenario_id") if isinstance(body, dict) else None
    obs = env.reset(scenario_id=scenario_id)
    return obs


@app.post("/step")
async def step(request: Request):
    """Advance the environment by one step."""
    body: dict = {}
    try:
        body = await request.json()
    except Exception:
        pass
    action = body.get("action") if isinstance(body, dict) else body
    observation, reward, done, info = env.step(action)
    return {
        "observation": observation,
        "reward": reward,
        "done": done,
        "info": info,
    }


@app.get("/state")
async def state():
    """Return the full current episode state."""
    return env.state()


@app.get("/tasks")
async def tasks():
    """Return the list of available tasks/scenarios."""
    return env.tasks()


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "scenarios_loaded": len(env._scenarios)}


# ---------------------------------------------------------------------------
# Root health check
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    """Root / health check for HF Spaces discovery."""
    return {"status": "ok", "app": "soc-triage-env", "version": "1.0.0"}


def main() -> None:
    """Entry point for the server."""
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)


if __name__ == "__main__":
    main()
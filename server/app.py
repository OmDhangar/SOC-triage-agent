"""
server/app.py — FastAPI server for the SOC Triage OpenEnv.

This module wires the SocTriageEnvironment scoring engine to five HTTP
endpoints that fulfil the OpenEnv specification contract:

  POST /reset   — start or restart an episode, return initial observation
  POST /step    — submit an agent action, return (obs, reward, done, info)
  GET  /state   — return full episode state (grader_score, step_scores, ...)
  GET  /tasks   — enumerate all 3 tasks (required by `openenv validate`)
  GET  /health  — liveness probe (required by Hugging Face Spaces)

All endpoints return JSON.  A global exception handler ensures that even
unhandled server errors return a JSON body — never an HTML 500 page.

CORS is fully open (allow_origins=["*"]) so the judging infrastructure
can reach the Space from any origin.

Startup note
------------
The environment singleton is created once at module import.  Scenarios
are loaded from the `scenarios/` directory relative to this file, which
Docker maps to `/app/scenarios`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# SocTriageEnvironment lives in the same directory inside the container
from soc_environment import SocTriageEnvironment  # type: ignore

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
    """
    Catch-all handler that converts any unhandled server exception to a
    JSON response with HTTP 500.

    This guarantees judges never see an HTML error page, which would break
    their JSON-parsing infrastructure.
    """
    log.error(
        "unhandled_exception",
        extra={"path": str(request.url), "error": str(exc), "type": type(exc).__name__},
    )
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "type": type(exc).__name__},
    )

# ---------------------------------------------------------------------------
# Environment singleton
# ---------------------------------------------------------------------------
# Path(__file__) resolves to /app/app.py inside Docker, so parent == /app.
# The COPY scenarios/ ./scenarios/ in Dockerfile puts them at /app/scenarios.
# For local development, they might be at ../scenarios if run from server/.
path_in_parent = Path(__file__).parent / "scenarios"
path_one_level_up = Path(__file__).parent.parent / "scenarios"

if path_in_parent.exists() and path_in_parent.is_dir():
    SCENARIOS_DIR = path_in_parent
elif path_one_level_up.exists() and path_one_level_up.is_dir():
    SCENARIOS_DIR = path_one_level_up
else:
    # Default back to standard Docker path
    SCENARIOS_DIR = path_in_parent

env = SocTriageEnvironment(scenarios_dir=SCENARIOS_DIR)

log.info(
    "server_ready",
    extra={"scenarios_dir": str(SCENARIOS_DIR), "scenarios_loaded": len(env._scenarios)},
)

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/reset")
async def reset(request: Request) -> JSONResponse:
    """
    Start or restart an episode.

    Accepts an optional JSON body: ``{"scenario_id": "hard_001"}``
    Also works with an empty body ``{}`` or no body at all — the
    OpenEnv validator sends an empty POST to this endpoint.

    Returns the initial observation dict for the chosen scenario.

    Response 200: observation dict
    """
    body: dict[str, Any] = {}
    try:
        # Body may be absent, empty, or contain scenario_id
        body = await request.json()
    except Exception:
        # No body or malformed JSON — treat as {} (use first scenario)
        pass

    scenario_id: str | None = body.get("scenario_id") if isinstance(body, dict) else None

    log.info("reset_called", extra={"scenario_id": scenario_id})
    obs = env.reset(scenario_id=scenario_id)
    return JSONResponse(content=obs)


@app.post("/step")
async def step(request: Request) -> JSONResponse:
    """
    Submit one agent action and receive the next observation plus reward.

    The body is the raw agent action — it may be a well-formed JSON dict,
    a JSON string, or any other format.  The 6-layer parser in
    soc_environment.py handles all of them.

    Response 200::

        {
          "observation": {...},
          "reward": 0.87,
          "done": true,
          "info": {"classification": 1.0, "severity": 0.67, ...}
        }
    """
    try:
        action_raw = await request.json()
    except Exception:
        # Body is not valid JSON — pass raw text to the action parser
        try:
            action_raw = (await request.body()).decode("utf-8")
        except Exception:
            action_raw = {}

    log.info("step_called", extra={"action_type": type(action_raw).__name__})
    obs, reward, done, info = env.step(action_raw)

    return JSONResponse(content={
        "observation": obs,
        "reward":      round(float(reward), 6),
        "done":        bool(done),
        "info":        info,
    })


@app.get("/state")
async def state() -> JSONResponse:
    """
    Return the full current episode state.

    Includes grader_score, step_number, accumulated_reward, step_scores,
    and the most recent observation.  This is what inference.py reads at
    the end of each episode to get the canonical grader_score.

    Response 200: SocState dict
    """
    log.info("state_called", extra={})
    return JSONResponse(content=env.state())


@app.get("/tasks")
async def tasks() -> JSONResponse:
    """
    Enumerate all tasks in this environment.

    Required by ``openenv validate`` — the validator GETs this endpoint
    to confirm 3 tasks are available before running episodes.

    Response 200::

        {
          "tasks": [
            {"id": "easy_001", "difficulty": "easy", "max_steps": 1, ...},
            {"id": "medium_001", ...},
            {"id": "hard_001", ...}
          ]
        }
    """
    log.info("tasks_called", extra={})
    return JSONResponse(content={"tasks": env.list_tasks()})


@app.get("/health")
async def health() -> JSONResponse:
    """
    Liveness probe required by Hugging Face Spaces.

    Returns HTTP 200 immediately — even if scenarios failed to load.
    The ``scenarios_loaded`` field lets operators diagnose load issues
    without causing the Space to restart in a crash loop.

    Response 200: ``{"status": "ok", "scenarios_loaded": N}``
    """
    return JSONResponse(content={
        "status":           "ok",
        "scenarios_loaded": len(env._scenarios),
    })
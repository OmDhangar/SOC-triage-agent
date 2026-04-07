"""
models.py — Typed dataclasses for the SOC Triage OpenEnv.

These three dataclasses (SocAction, SocObservation, SocState) define the
complete data contract between the agent and the environment:

  • SocAction      — everything the agent submits each step
  • SocObservation — everything the environment shows the agent each step
  • SocState       — internal book-keeping, returned from GET /state

Fallback stubs allow the file to be imported even when openenv-core is not
installed (e.g. running locally without the full hackathon SDK).

Design decisions:
  • All SocAction fields have safe defaults so a partially-populated dict never
    crashes the scorer — missing fields just score 0.0 for that component.
  • validate() never raises; it collects warnings and returns them, leaving
    the caller free to log or ignore them.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# OpenEnv base-class import with graceful fallback
# ---------------------------------------------------------------------------
try:
    from openenv.core import Action, Observation, State  # type: ignore
except ImportError:  # pragma: no cover
    from dataclasses import dataclass

    @dataclass
    class Action:  # type: ignore
        """Stub base class used when openenv-core is not installed."""
        pass

    @dataclass
    class Observation:  # type: ignore
        """Stub base class used when openenv-core is not installed."""
        pass

    @dataclass
    class State:  # type: ignore
        """Stub base class used when openenv-core is not installed."""
        pass


from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Canonical valid-value sets (mirrors soc_environment.py constants)
# ---------------------------------------------------------------------------

VALID_CLASSIFICATIONS = frozenset({
    "malware", "ransomware", "trojan", "apt", "phishing", "spear_phishing",
    "credential_theft", "lateral_move", "privilege_esc", "persistence",
    "data_exfil", "c2_communication", "false_positive", "unknown",
})

VALID_SEVERITIES = frozenset({"critical", "high", "medium", "low", "info"})

VALID_ACTIONS = frozenset({
    "isolate_host", "block_ip", "escalate_to_tier2", "quarantine_file",
    "reset_credentials", "monitor_and_watch", "create_ticket",
    "close_false_positive",
})


# ---------------------------------------------------------------------------
# SocAction — what the agent submits each step
# ---------------------------------------------------------------------------

@dataclass
class SocAction(Action):
    """
    Agent's triage decision for one step of a SOC incident investigation.

    All fields carry sensible defaults so that a partially-populated action
    (e.g. parsed from malformed LLM output) never crashes the scorer.
    Each missing/wrong field scores 0.0 for its component; the episode
    continues normally.

    Fields
    ------
    classification : str
        Threat category.  One of VALID_CLASSIFICATIONS.
    severity : str
        Urgency level.  One of VALID_SEVERITIES.
    risk_score : float
        Continuous risk on [0.0, 10.0].  Scored by proximity to ground truth.
    recommended_action : str
        Response action.  One of VALID_ACTIONS.
    correlated_incidents : list[str]
        Alert IDs the agent believes are part of the same incident chain.
        Scored by Jaccard similarity against ground truth.
    summary : str
        2–3 sentence analyst note.  Scored by weighted keyword overlap.
    mitre_tactics : list[str]
        Optional enrichment — not scored, for display only.
    iocs : list[str]
        Optional enrichment — not scored, for display only.
    confidence : float
        Agent's self-reported confidence on [0.0, 1.0].  Not scored.
    """

    classification: str = "unknown"
    severity: str = "medium"
    risk_score: float = 5.0
    recommended_action: str = "monitor_and_watch"
    correlated_incidents: list = field(default_factory=list)
    summary: str = ""
    mitre_tactics: list = field(default_factory=list)
    iocs: list = field(default_factory=list)
    confidence: float = 0.5

    def validate(self) -> list[str]:
        """
        Return a list of human-readable warning strings for out-of-enum values.

        Never raises.  Never modifies any field.  Callers may log or discard
        the returned list as they see fit.

        Returns
        -------
        list[str]
            Empty list means the action is fully valid.
        """
        warnings: list[str] = []

        if self.classification not in VALID_CLASSIFICATIONS:
            warnings.append(
                f"Unknown classification '{self.classification}'. "
                f"Valid: {sorted(VALID_CLASSIFICATIONS)}"
            )

        if self.severity not in VALID_SEVERITIES:
            warnings.append(
                f"Unknown severity '{self.severity}'. "
                f"Valid: {sorted(VALID_SEVERITIES)}"
            )

        if not (0.0 <= self.risk_score <= 10.0):
            warnings.append(
                f"risk_score {self.risk_score} outside [0, 10]."
            )

        if self.recommended_action not in VALID_ACTIONS:
            warnings.append(
                f"Unknown recommended_action '{self.recommended_action}'. "
                f"Valid: {sorted(VALID_ACTIONS)}"
            )

        if not isinstance(self.correlated_incidents, list):
            warnings.append(
                f"correlated_incidents should be a list, got "
                f"{type(self.correlated_incidents).__name__}."
            )

        if not (0.0 <= self.confidence <= 1.0):
            warnings.append(
                f"confidence {self.confidence} outside [0, 1]."
            )

        return warnings


# ---------------------------------------------------------------------------
# SocObservation — what the environment shows the agent each step
# ---------------------------------------------------------------------------

@dataclass
class SocObservation(Observation):
    """
    Everything the agent can see at one step of a SOC episode.

    The environment delivers a *progressive* view: in multi-step scenarios
    each new step reveals one additional alert, mirroring how a real SOC
    analyst receives alerts over time.

    Fields
    ------
    scenario_id : str
        Unique scenario identifier (e.g. "hard_001").
    difficulty : str
        One of "easy", "medium", "hard".
    step_number : int
        Current step, 1-indexed (matches ground_truth key "step_N").
    max_steps : int
        Total steps in this episode.
    alerts : list[dict]
        Alert dicts visible so far.  Length grows each step for medium/hard.
    context : dict
        Network segment, asset criticality, SOC tier, and other metadata.
    threat_intel : dict
        Mock VirusTotal VT hits, MITRE ATT&CK technique mappings, etc.
    previous_actions : list[dict]
        All actions the agent has taken so far this episode, in order.
        Lets the agent build on its prior reasoning across steps.
    instructions : str
        Plain-English task description telling the agent exactly what to do.
    """

    scenario_id: str = ""
    difficulty: str = "easy"
    step_number: int = 1
    max_steps: int = 1
    alerts: list = field(default_factory=list)
    context: dict = field(default_factory=dict)
    threat_intel: dict = field(default_factory=dict)
    previous_actions: list = field(default_factory=list)
    instructions: str = ""


# ---------------------------------------------------------------------------
# SocState — internal episode bookkeeping, returned by GET /state
# ---------------------------------------------------------------------------

@dataclass
class SocState(State):
    """
    Full episode state snapshot, returned by GET /state.

    Used by the OpenEnv validator and by inference.py to retrieve the final
    grader_score after an episode closes.

    Fields
    ------
    scenario_id : str
        Active scenario.
    difficulty : str
        One of "easy", "medium", "hard".
    step_number : int
        Steps completed so far (0 before first step).
    max_steps : int
        Total steps configured for this scenario.
    done : bool
        True when step_number >= max_steps or environment was reset.
    accumulated_reward : float
        Sum of all per-step rewards earned so far.
    grader_score : float
        max(0.0, min(1.0, accumulated_reward / max_steps)).
        This is the OpenEnv grader score — always in [0, 1].
    step_scores : list[dict]
        Per-step breakdown dicts: each entry has 'step', 'reward', and
        per-component sub-scores plus any penalty info.
    current_observation : dict
        Last observation returned by the environment, as a plain dict.
    """

    scenario_id: str = ""
    difficulty: str = "easy"
    step_number: int = 0
    max_steps: int = 1
    done: bool = False
    accumulated_reward: float = 0.0
    grader_score: float = 0.0
    step_scores: list = field(default_factory=list)
    current_observation: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON responses."""
        return {
            "scenario_id":          self.scenario_id,
            "difficulty":           self.difficulty,
            "step_number":          self.step_number,
            "max_steps":            self.max_steps,
            "done":                 self.done,
            "accumulated_reward":   round(self.accumulated_reward, 4),
            "grader_score":         round(self.grader_score, 4),
            "step_scores":          self.step_scores,
            "current_observation":  self.current_observation,
        }
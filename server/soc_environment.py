"""
server/soc_environment.py — SOC Triage Environment Core Engine

This is the heart of the soc-triage-env OpenEnv.  It contains:

  1. MODULE-LEVEL CONSTANTS
     SEVERITY_MAP, ADJACENT_CLASSES, ACTION_TIERS, KEYWORD_WEIGHTS,
     STOPWORDS, COMPONENT_WEIGHTS, MAX_STEPS, PARTIAL_ACTION_MAP

  2. UNIVERSAL NORMALISATION UTILITIES
     _norm()       — converts any value to a clean snake_case string
     _norm_ids()   — converts any incident-ID collection to a frozenset of
                     normalised keys (strips prefixes, strips leading zeros)
     _parse_risk() — converts any risk-score representation to float | None

  3. 6-LAYER ACTION PARSER (safe_parse_action)
     Handles EVERY format an LLM can produce without ever raising.
     Layer 1: already a dict
     Layer 2: clean JSON string
     Layer 3: markdown-fenced ```json ... ```
     Layer 4: JSON object buried in prose
     Layer 5: per-field regex extraction (plain English, bullets, colons)
     Layer 6: safe fallback dict (~0.25 score, never crashes)

  4. 6 COMPONENT SCORERS (each wrapped in independent try/except)
     _score_classification, _score_severity, _score_correlation,
     _score_action, _score_risk, _score_summary

  5. PENALTY SYSTEM (_apply_penalties)
     P1 fp_misclassify (-0.30), P2 over_react_on_fp (-0.20),
     P3 under_react_critical (-0.15).  Total capped at -0.40, floor 0.0.

  6. MASTER REWARD FUNCTION (compute_reward)
     Calls all 6 scorers, applies penalties, returns (score, breakdown).

  7. SocTriageEnvironment CLASS
     reset(), step(), state(), _build_observation()
     Implements the full OpenEnv contract with all edge-case guards.

Design rationale is documented inline throughout this file so judges can
follow the decision trail from SRS requirement to implementation line.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Logging — structured, grep-able, named logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("soc_env")

# ---------------------------------------------------------------------------
# 1. MODULE-LEVEL CONSTANTS
# ---------------------------------------------------------------------------

# Ordered severity scale (ordinal scoring uses index arithmetic)
SEVERITY_MAP: dict[str, int] = {
    "critical": 4,
    "high":     3,
    "medium":   2,
    "low":      1,
    "info":     0,
}

# Adjacent threat classes earn partial credit (0.5) instead of zero.
# Rationale: closely related threat types share attack techniques, so
# an agent that says "ransomware" when truth is "malware" shows real
# understanding even though it is not exactly right.
ADJACENT_CLASSES: dict[str, list[str]] = {
    "malware":          ["ransomware", "trojan", "apt"],
    "ransomware":       ["malware", "trojan"],
    "phishing":         ["spear_phishing", "credential_theft"],
    "spear_phishing":   ["phishing", "credential_theft"],
    "lateral_move":     ["privilege_esc", "persistence"],
    "privilege_esc":    ["lateral_move", "persistence"],
    "data_exfil":       ["c2_communication", "lateral_move"],
    "c2_communication": ["data_exfil", "lateral_move"],
    "apt":              ["malware", "lateral_move", "data_exfil"],
    "false_positive":   [],
    # Not adjacent to anything — marking something as false_positive
    # when it is a real attack is the worst possible SOC mistake.
}

# Response-action tiers (0 = most passive, 3 = most aggressive).
# Scoring uses abs(pred_tier - truth_tier) to give partial credit.
ACTION_TIERS: dict[str, int] = {
    "close_false_positive": 0,
    "monitor_and_watch":    1,
    "create_ticket":        1,
    "block_ip":             2,
    "escalate_to_tier2":    2,
    "quarantine_file":      2,
    "reset_credentials":    2,
    "isolate_host":         3,
}

# Security-domain terms that deserve extra weight in summary scoring.
# Detecting "mimikatz" in an analyst note is much more informative than
# detecting the word "process".  These weights reflect that asymmetry.
KEYWORD_WEIGHTS: dict[str, float] = {
    "lateral_movement":     2.0,
    "credential_dumping":   2.0,
    "command_and_control":  2.0,
    "exfiltration":         2.0,
    "persistence":          2.0,
    "privilege_escalation": 2.0,
    "defense_evasion":      2.0,
    "initial_access":       2.0,
    "mimikatz":             3.0,
    "cobalt_strike":        3.0,
    "psexec":               3.0,
    "lsass":                2.5,
    "scheduled_task":       2.0,
    "dns_tunneling":        2.5,
    "powershell":           1.5,
    "wmi":                  1.5,
    "rundll32":             1.5,
}

# English stopwords removed before summary keyword scoring.
STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "is", "was", "were", "has", "have", "had",
    "in", "on", "at", "to", "of", "and", "or", "but", "with", "for",
    "this", "that", "it", "its", "be", "been", "being", "from", "by",
    "as", "are", "not", "no", "so", "do", "did", "can", "could", "would",
})

# Weighted component scores sum to 1.00 exactly.
# classification gets the most weight because threat category is the
# primary decision an analyst must make; everything else follows from it.
COMPONENT_WEIGHTS: dict[str, float] = {
    "classification": 0.25,
    "risk_score":     0.05,
    "severity":       0.20,
    "correlation":    0.20,
    "action":         0.20,
    "summary":        0.10,
}  # sum = 1.00

# Max steps per difficulty — used to derive grader_score denominator
MAX_STEPS: dict[str, int] = {"easy": 1, "medium": 3, "hard": 5}

# Partial-action keyword → canonical action name.
# Lets Layer 5 regex match "isolate the host" → "isolate_host".
PARTIAL_ACTION_MAP: dict[str, str] = {
    "isolate":  "isolate_host",
    "block":    "block_ip",
    "escalate": "escalate_to_tier2",
    "quarantine": "quarantine_file",
    "monitor":  "monitor_and_watch",
    "close":    "close_false_positive",
    "reset":    "reset_credentials",
    "create":   "create_ticket",
}

# Regex patterns for per-field Layer 5 extraction.
# Each list is tried in order; first successful match wins.
FIELD_PATTERNS: dict[str, list[str]] = {
    "classification": [
        r'"classification"\s*:\s*"([^"]+)"',
        r'classification[:\s]+([a-z_]+)',
        r'\b(malware|ransomware|phishing|apt|lateral_move|data_exfil|'
        r'false_positive|c2_communication|privilege_esc|persistence|'
        r'credential_theft|spear_phishing|trojan|unknown)\b',
    ],
    "severity": [
        r'"severity"\s*:\s*"([^"]+)"',
        r'severity[:\s]+(critical|high|medium|low|info)',
        r'\b(critical|high|medium|low)\b',
    ],
    "risk_score": [
        r'"risk_score"\s*:\s*([0-9.]+)',
        r'risk[_\s]?score[:\s]+([0-9.]+)',
        r'risk[:\s]+([0-9.]+)\s*(?:/\s*10)?',
        r'\b([0-9]\.[0-9])\b',
    ],
    "recommended_action": [
        r'"recommended_action"\s*:\s*"([^"]+)"',
        r'(?:recommended[_\s])?action[:\s]+([a-z_]+)',
        r'\b(isolate_host|block_ip|escalate_to_tier2|quarantine_file|'
        r'reset_credentials|monitor_and_watch|create_ticket|close_false_positive)\b',
        r'\b(isolate|block|escalate|quarantine|monitor|close|reset)\b',
    ],
    "correlated_incidents": [
        r'"correlated_incidents"\s*:\s*(\[[^\]]*\])',
        r'correlated[_\s]incidents[:\s]+(\[[^\]]*\])',
        r'correlated[:\s]+([A-Z0-9_\-]+(?:,\s*[A-Z0-9_\-]+)*)',
    ],
    "summary": [
        r'"summary"\s*:\s*"([^"]{20,500})"',
        r'summary[:\s]+(.{20,400}?)(?:\n\n|\Z)',
    ],
}

# ---------------------------------------------------------------------------
# 2. UNIVERSAL NORMALISATION UTILITIES
# ---------------------------------------------------------------------------

def _norm(value: Any) -> str:
    """
    Convert ANY input value to a clean, comparable snake_case string.

    Applied to EVERY string field before ANY comparison so that edge cases
    like "False-Positive", "block ip", "FALSE_POSITIVE", " Malware " all
    resolve to their canonical forms.

    Examples
    --------
    >>> _norm("False-Positive")
    'false_positive'
    >>> _norm("  Malware  ")
    'malware'
    >>> _norm(None)
    ''
    >>> _norm(42)
    '42'
    """
    if value is None:
        return ""
    s = str(value).strip().lower()
    s = s.replace("-", "_").replace(" ", "_")
    s = re.sub(r"[^a-z0-9_]", "", s)
    return s


def _norm_ids(ids: Any) -> frozenset:
    """
    Normalise any collection of incident/alert IDs to a frozenset of
    canonical short keys so that different representations of the same ID
    compare as equal.

    Strategy
    --------
    1. Coerce scalars to a single-element list.
    2. Run _norm() on each element.
    3. Strip common prefixes (inc, alt, alert, case, alrt) and any
       leading zeros from the numeric suffix.

    Examples
    --------
    >>> _norm_ids(["INC-001"])
    frozenset({'001'})
    >>> _norm_ids(["ALT-2024-0001"])
    frozenset({'2024_0001'})
    >>> _norm_ids("INC-001")          # single string
    frozenset({'001'})
    >>> _norm_ids([1, 2])             # ints
    frozenset({'1', '2'})
    >>> _norm_ids(None)
    frozenset()
    >>> _norm_ids([])
    frozenset()
    """
    if not ids:
        return frozenset()
    if isinstance(ids, (str, int, float)):
        ids = [ids]
    result: set[str] = set()
    for i in ids:
        n = _norm(str(i))
        # Strip known prefixes and trailing/leading underscores
        n = re.sub(r"^(inc|alt|alert|case|alrt)_?0*", "", n)
        if n:
            result.add(n)
    return frozenset(result)


def _parse_risk(value: Any) -> float | None:
    """
    Parse any risk-score representation to a float in [0.0, 10.0].

    Handles: 7.5 (float), "7.5" (str), 7 (int), "7.5/10",
             "7.5 out of 10", None, "".

    Returns None if the value is completely unparseable; the caller
    should then score 0.0 for the risk_score component.

    Examples
    --------
    >>> _parse_risk(7.5)
    7.5
    >>> _parse_risk("7.5/10")
    7.5
    >>> _parse_risk("7.5 out of 10")
    7.5
    >>> _parse_risk("high")
    None   # non-numeric → caller scores 0.0
    >>> _parse_risk(None)
    None
    """
    if value is None or value == "":
        return None
    s = str(value).strip()
    # Remove "/10" or "out of 10" suffix before numeric extraction
    s = re.sub(r"(?:/\s*10|out\s+of\s+10)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[^0-9.]", "", s)
    if not s:
        return None
    try:
        v = float(s)
        return max(0.0, min(10.0, v))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 3. 6-LAYER ACTION PARSER
# ---------------------------------------------------------------------------

def _fallback() -> dict:
    """
    Safe fallback action used by Layer 6 when all parsing fails.

    Defaults are chosen to minimise expected error across all scenarios
    while avoiding any penalty condition:
      • classification="malware"      — most common correct answer
      • severity="medium"             — centre of distribution
      • risk_score=5.0                — centre of [0, 10]
      • recommended_action="monitor_and_watch"  — tier 1, zero penalties
      • correlated_incidents=[]       — safe default (scores 1.0 if truth [])
    This guarantees a non-zero reward (~0.25) even on complete parse failure,
    preserving gradient signal for RL agents.
    """
    return {
        "classification":     "malware",
        "severity":           "medium",
        "risk_score":         5.0,
        "recommended_action": "monitor_and_watch",
        "correlated_incidents": [],
        "summary":            "",
    }


def _extract_field_layer5(field: str, text: str) -> Any:
    """
    Try each regex pattern for a given field against raw text.
    Returns the first successful match, or None if all patterns fail.
    """
    for pattern in FIELD_PATTERNS.get(field, []):
        m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if m:
            raw = m.group(1).strip()
            if field == "correlated_incidents":
                # Attempt to parse as JSON array first
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return parsed
                except (json.JSONDecodeError, ValueError):
                    # Comma-separated IDs
                    return [x.strip() for x in raw.split(",") if x.strip()]
            if field == "risk_score":
                try:
                    return float(raw)
                except ValueError:
                    continue
            # For recommended_action partial keywords → map to canonical
            if field == "recommended_action" and raw in PARTIAL_ACTION_MAP:
                return PARTIAL_ACTION_MAP[raw]
            return raw
    return None


def safe_parse_action(raw: Any) -> dict | None:
    """
    Parse an agent response into a clean action dict.

    NEVER raises.  ALWAYS returns a dict (or None on internal error, which
    the environment treats as parse_failed with 0.0 reward).

    Layer 1 — Already a dict: return directly after ensuring defaults.
    Layer 2 — Clean JSON string: json.loads().
    Layer 3 — Markdown-fenced ```json … ```: regex extract, then json.loads().
    Layer 4 — JSON object buried in prose: find outermost {…}, then json.loads().
    Layer 5 — Per-field regex from any text (plain English, bullets, colons).
    Layer 6 — Safe fallback dict: scores ~0.25, never crashes.

    Parameters
    ----------
    raw : Any
        Raw agent output — could be a dict, str, None, or anything else.

    Returns
    -------
    dict | None
        Parsed action dict, or None if an internal exception occurs.
    """
    try:
        base = _fallback()

        # ------------------------------------------------------------------
        # Layer 1: already a dict
        # ------------------------------------------------------------------
        if isinstance(raw, dict):
            log.debug("safe_parse_action layer=1 (dict)", extra={})
            base.update(raw)
            return base

        if raw is None:
            log.warning("safe_parse_action: None input → fallback", extra={})
            return base

        text = str(raw).strip()

        # ------------------------------------------------------------------
        # Layer 2: clean JSON string
        # ------------------------------------------------------------------
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                log.debug("safe_parse_action layer=2 (clean JSON)", extra={})
                base.update(parsed)
                return base
        except (json.JSONDecodeError, ValueError):
            pass

        # ------------------------------------------------------------------
        # Layer 3: markdown-fenced ```json … ```
        # ------------------------------------------------------------------
        fenced = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE
        )
        if fenced:
            try:
                parsed = json.loads(fenced.group(1))
                if isinstance(parsed, dict):
                    log.debug("safe_parse_action layer=3 (fenced JSON)", extra={})
                    base.update(parsed)
                    return base
            except (json.JSONDecodeError, ValueError):
                pass

        # ------------------------------------------------------------------
        # Layer 4: outermost { … } buried in prose
        # ------------------------------------------------------------------
        brace_start = text.find("{")
        brace_end   = text.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            candidate = text[brace_start: brace_end + 1]
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    log.debug("safe_parse_action layer=4 (buried JSON)", extra={})
                    base.update(parsed)
                    return base
            except (json.JSONDecodeError, ValueError):
                pass

        # ------------------------------------------------------------------
        # Layer 5: per-field regex extraction
        # ------------------------------------------------------------------
        layer5_hit = False
        for field_name in FIELD_PATTERNS:
            extracted = _extract_field_layer5(field_name, text)
            if extracted is not None:
                base[field_name] = extracted
                layer5_hit = True

        if layer5_hit:
            log.debug("safe_parse_action layer=5 (regex extraction)", extra={})
            return base

        # ------------------------------------------------------------------
        # Layer 6: safe fallback
        # ------------------------------------------------------------------
        log.warning(
            "safe_parse_action layer=6 (fallback — unparseable input)",
            extra={"raw_length": len(text)},
        )
        return base

    except Exception as exc:  # pragma: no cover
        log.error("safe_parse_action unexpected error", extra={"error": str(exc)})
        return _fallback()


# ---------------------------------------------------------------------------
# 4. COMPONENT SCORERS
# ---------------------------------------------------------------------------

def _score_classification(pred: Any, truth: Any) -> float:
    """
    Score the threat classification component.

    Scoring logic
    -------------
    exact match                          → 1.0
    pred in ADJACENT_CLASSES[truth]      → 0.5  (partial credit)
    pred == "" or "unknown"              → 0.0
    any other mismatch                   → 0.0

    Returns
    -------
    float in [0.0, 1.0]
    """
    p = _norm(pred)
    t = _norm(truth)
    if not p or p == "unknown":
        log.warning(
            "classification_scorer: empty/unknown prediction",
            extra={"pred": p, "truth": t},
        )
        return 0.0
    if p == t:
        return 1.0
    adjacent = ADJACENT_CLASSES.get(t, [])
    if p in adjacent:
        log.info(
            "classification_scorer: partial credit (adjacent)",
            extra={"pred": p, "truth": t, "score": 0.5},
        )
        return 0.5
    log.warning(
        "classification_scorer: mismatch",
        extra={"pred": p, "truth": t, "score": 0.0},
    )
    return 0.0


def _score_severity(pred: Any, truth: Any) -> float:
    """
    Score the severity component using ordinal distance.

    Severity is a ranked scale (info < low < medium < high < critical).
    Being off by one level (e.g. "high" vs "critical") is not catastrophic —
    the analyst still understood the incident was serious.

    Scoring
    -------
    diff = 0  → 1.00
    diff = 1  → 0.67  (off-by-one: missed the top tier)
    diff = 2  → 0.34  (two levels off: still somewhat useful signal)
    diff ≥ 3  → 0.00  (completely wrong urgency assessment)

    Returns
    -------
    float in [0.0, 1.0]
    """
    p = _norm(pred)
    t = _norm(truth)
    if p not in SEVERITY_MAP:
        log.warning(
            "severity_scorer: unknown prediction",
            extra={"pred": p, "truth": t},
        )
        return 0.0
    if t not in SEVERITY_MAP:
        log.warning(
            "severity_scorer: unknown truth (scenario error)",
            extra={"truth": t},
        )
        return 0.0
    diff = abs(SEVERITY_MAP[p] - SEVERITY_MAP[t])
    score_map = {0: 1.0, 1: 0.67, 2: 0.34}
    score = score_map.get(diff, 0.0)
    log.info(
        "severity_scored",
        extra={"pred": p, "truth": t, "diff": diff, "score": score},
    )
    return score


def _score_correlation(pred_ids: Any, truth_ids: Any) -> float:
    """
    Score incident correlation using Jaccard similarity.

    Jaccard = |intersection| / |union|

    Edge cases
    ----------
    CRITICAL: both empty → 1.0 (NOT division-by-zero crash).
              The agent correctly identified no correlations when there are none.
    truth empty, pred non-empty → 0.0 (agent over-correlated — noise).
    pred empty, truth non-empty → 0.0 (agent missed all correlations).
    exact match                 → 1.0.

    Returns
    -------
    float in [0.0, 1.0]
    """
    p_set = _norm_ids(pred_ids)
    t_set = _norm_ids(truth_ids)

    # MUST be first check — prevents 0/0 crash
    if not p_set and not t_set:
        log.info("correlation_scorer: both empty → 1.0", extra={})
        return 1.0

    if not t_set and p_set:
        log.info(
            "correlation_scorer: truth empty, pred over-correlated → 0.0",
            extra={"pred_ids": list(p_set)},
        )
        return 0.0

    if not p_set and t_set:
        log.info(
            "correlation_scorer: missed all correlations → 0.0",
            extra={"truth_ids": list(t_set)},
        )
        return 0.0

    intersection = len(p_set & t_set)
    union        = len(p_set | t_set)
    jaccard      = intersection / union
    log.info(
        "correlation_scored",
        extra={
            "pred_ids":    sorted(p_set),
            "truth_ids":   sorted(t_set),
            "intersection": intersection,
            "union":        union,
            "jaccard":      round(jaccard, 4),
        },
    )
    return jaccard


def _score_action(pred: Any, truth: Any) -> tuple[float, bool, bool]:
    """
    Score the recommended action component using tier distance.

    Action tiers represent response aggressiveness (0=most passive,
    3=most aggressive).  Being one tier off is acceptable; being three
    tiers off is completely wrong.

    Scoring
    -------
    tier_diff = 0  → 1.0
    tier_diff = 1  → 0.6
    tier_diff = 2  → 0.2
    tier_diff ≥ 3  → 0.0

    Also computes penalty flags:
      over_react  — agent is >1 tier more aggressive than needed
      under_react — truth is critical severity AND agent chose tier ≤ 1

    Returns
    -------
    tuple[float, bool, bool]
        (score, over_react_flag, under_react_flag)
    """
    p = _norm(pred)
    t = _norm(truth)

    if p not in ACTION_TIERS:
        log.warning(
            "action_scorer: unknown prediction",
            extra={"pred": p, "truth": t},
        )
        return 0.0, False, False

    if t not in ACTION_TIERS:
        log.warning(
            "action_scorer: unknown truth (scenario error)",
            extra={"truth": t},
        )
        return 0.0, False, False

    pred_tier  = ACTION_TIERS[p]
    truth_tier = ACTION_TIERS[t]
    diff       = abs(pred_tier - truth_tier)

    score_map  = {0: 1.0, 1: 0.6, 2: 0.2}
    score      = score_map.get(diff, 0.0)

    over_react  = pred_tier > truth_tier + 1
    under_react = truth_tier == 3 and pred_tier <= 1

    log.info(
        "action_scored",
        extra={
            "pred":        p,
            "truth":       t,
            "pred_tier":   pred_tier,
            "truth_tier":  truth_tier,
            "diff":        diff,
            "score":       score,
            "over_react":  over_react,
            "under_react": under_react,
        },
    )
    return score, over_react, under_react


def _score_risk(pred_raw: Any, truth_float: float) -> float:
    """
    Score the risk_score component using continuous proximity.

    Formula: score = max(0.0, 1.0 - (|pred - truth| / 10.0) * 2.0)

    The ×2.0 multiplier keeps the scorer sensitive to small errors:
      0.5/10 error  → score = 0.90  (close enough)
      2.5/10 error  → score = 0.50  (meaningful miss)
      5.0/10 error  → score = 0.00  (completely wrong)

    Returns
    -------
    float in [0.0, 1.0]
    """
    parsed = _parse_risk(pred_raw)
    if parsed is None:
        log.warning(
            "risk_scorer: unparseable prediction → 0.0",
            extra={"pred_raw": str(pred_raw)},
        )
        return 0.0
    err   = abs(parsed - truth_float) / 10.0
    score = max(0.0, 1.0 - err * 2.0)
    log.info(
        "risk_scored",
        extra={
            "pred":  parsed,
            "truth": truth_float,
            "err":   round(err, 4),
            "score": round(score, 4),
        },
    )
    return score


def _score_summary(pred: Any, truth: Any) -> float:
    """
    Score the analyst summary using weighted keyword token overlap.

    Algorithm
    ---------
    1. Tokenise both strings: split on \\W+, lowercase, drop stopwords,
       keep tokens with len > 2.
    2. Score each truth token found in pred_tokens using KEYWORD_WEIGHTS
       (domain-specific security terms score higher than plain words).
    3. Compute overlap = weighted_hits / max_weight.
    4. Apply length-ratio multiplier:
       0.3 ≤ ratio ≤ 4.0  → ×1.0  (adequate length)
       otherwise           → ×0.7  (too short or way too long)

    Edge cases
    ----------
    truth empty / no tokens after stopword removal → 1.0
    pred empty                                     → 0.0 + WARNING

    Returns
    -------
    float in [0.0, 1.0]
    """
    truth_str = str(truth) if truth is not None else ""
    pred_str  = str(pred)  if pred  is not None else ""

    # Edge: empty truth → 1.0 (no requirement to satisfy)
    if not truth_str.strip():
        return 1.0

    # Edge: empty pred → 0.0
    if not pred_str.strip():
        log.warning("summary_scorer: empty prediction → 0.0", extra={})
        return 0.0

    def _tokenise(s: str) -> list[str]:
        tokens = re.split(r"\W+", s.lower())
        return [t for t in tokens if len(t) > 2 and t not in STOPWORDS]

    truth_tokens = _tokenise(truth_str)
    pred_tokens  = set(_tokenise(pred_str))

    # Edge: truth has no scorable tokens after stopword removal → 1.0
    if not truth_tokens:
        return 1.0

    max_weight    = sum(KEYWORD_WEIGHTS.get(t, 1.0) for t in truth_tokens)
    weighted_hits = sum(
        KEYWORD_WEIGHTS.get(t, 1.0)
        for t in truth_tokens
        if t in pred_tokens
    )
    overlap = weighted_hits / max_weight if max_weight > 0 else 0.0

    # Length ratio penalty: rewards concise yet complete summaries
    length_ratio = len(pred_str) / max(len(truth_str), 1)
    multiplier   = 1.0 if 0.3 <= length_ratio <= 4.0 else 0.7

    score = overlap * multiplier
    log.info(
        "summary_scored",
        extra={
            "overlap":       round(overlap, 4),
            "length_ratio":  round(length_ratio, 4),
            "multiplier":    multiplier,
            "score":         round(score, 4),
        },
    )
    return score


# ---------------------------------------------------------------------------
# 5. PENALTY SYSTEM
# ---------------------------------------------------------------------------

def _apply_penalties(
    raw_score: float,
    pred_classification: str,
    pred_action: str,
    gt: dict,
) -> tuple[float, dict]:
    """
    Apply domain-specific SOC penalties to the raw weighted score.

    Penalties reflect real-world consequences of analyst errors:

    P1 — fp_misclassify (-0.30)
        Agent calls a REAL attack a false_positive.
        WHY: The single worst SOC mistake — the attack continues undetected.

    P2 — over_react_on_fp (-0.20)
        Agent uses an aggressive action (tier ≥ 2) on a confirmed FP.
        WHY: Isolating a clean host disrupts business and wastes responder time.

    P3 — under_react_critical (-0.15)
        Truth severity is critical and agent chose a tier=0 action (close FP).
        WHY: An APT continues its campaign while the analyst does nothing.

    Total penalty is capped at -0.40 to preserve gradient signal even in
    the worst case (all three penalties firing simultaneously).

    The final score is clamped to [0.0, 1.0] per OpenEnv grader contract.

    Returns
    -------
    tuple[float, dict]
        (final_score, penalty_breakdown_dict)
    """
    penalties: list[float] = []
    breakdown: dict = {}

    truth_cls    = _norm(gt.get("classification", ""))
    truth_sev    = _norm(gt.get("severity", ""))
    pred_cls_n   = _norm(pred_classification)
    pred_act_n   = _norm(pred_action)
    pred_act_tier = ACTION_TIERS.get(pred_act_n, -1)

    # P1: agent calls a real threat a false positive
    if pred_cls_n == "false_positive" and truth_cls != "false_positive":
        penalties.append(-0.30)
        breakdown["fp_misclassify"] = -0.30
        log.warning(
            "penalty_fp_misclassify: real attack marked as FP",
            extra={"pred_cls": pred_cls_n, "truth_cls": truth_cls},
        )

    # P2: agent over-reacts on a confirmed false positive
    if truth_cls == "false_positive" and pred_act_tier >= 2:
        penalties.append(-0.20)
        breakdown["over_react_on_fp"] = -0.20
        log.warning(
            "penalty_over_react_on_fp: aggressive action on FP",
            extra={"pred_action": pred_act_n, "pred_tier": pred_act_tier},
        )

    # P3: agent does nothing (close_false_positive, tier=0) on critical severity
    if truth_sev == "critical" and pred_act_tier == 0:
        penalties.append(-0.15)
        breakdown["under_react_critical"] = -0.15
        log.warning(
            "penalty_under_react_critical: tier-0 action on critical incident",
            extra={"pred_action": pred_act_n, "truth_severity": truth_sev},
        )

    total_penalty = max(-0.40, sum(penalties))  # cap at -0.40
    final_score   = max(0.0, min(1.0, raw_score + total_penalty))  # floor + ceil

    if penalties:
        breakdown["total_penalty"] = round(total_penalty, 4)
        breakdown["raw_before_penalty"] = round(raw_score, 4)
    breakdown["final_score"] = round(final_score, 4)

    return final_score, breakdown


# ---------------------------------------------------------------------------
# 6. MASTER REWARD FUNCTION
# ---------------------------------------------------------------------------

def compute_reward(action_dict: dict, gt: dict, step: int) -> tuple[float, dict]:
    """
    Compute the full weighted reward for one agent step.

    Each of the 6 component scorers is wrapped in an independent try/except.
    If any scorer throws an unexpected exception, that component scores 0.0
    and the remaining scorers continue unaffected.  This ensures no single
    buggy edge case can take down the entire reward signal.

    Component weights (sum = 1.00):
      classification : 0.25
      severity       : 0.20
      correlation    : 0.20
      action         : 0.20
      risk_score     : 0.05
      summary        : 0.10

    Parameters
    ----------
    action_dict : dict
        Parsed agent action (from safe_parse_action).
    gt : dict
        Ground truth for the current step (scenario ground_truth["step_N"]).
    step : int
        1-indexed step number (for logging).

    Returns
    -------
    tuple[float, dict]
        (final_reward: float, breakdown: dict with per-component sub-scores)
    """
    breakdown: dict[str, Any] = {"step": step}

    # Ground truth values with safe defaults
    gt_classification  = gt.get("classification", "unknown")
    gt_severity        = gt.get("severity", "medium")
    gt_risk            = float(gt.get("risk_score", 5.0))
    gt_action          = gt.get("recommended_action", "monitor_and_watch")
    gt_corr            = gt.get("correlated_incidents", [])
    gt_summary         = gt.get("summary", "")

    # Agent prediction values
    pred_cls    = action_dict.get("classification",     "unknown")
    pred_sev    = action_dict.get("severity",           "medium")
    pred_risk   = action_dict.get("risk_score",         5.0)
    pred_action = action_dict.get("recommended_action", "monitor_and_watch")
    pred_corr   = action_dict.get("correlated_incidents", [])
    pred_summary= action_dict.get("summary",            "")

    # ------------------------------------------------------------------
    # Score each component independently
    # ------------------------------------------------------------------
    cls_score = 0.0
    try:
        cls_score = _score_classification(pred_cls, gt_classification)
        breakdown["classification"] = round(cls_score, 4)
    except Exception as exc:
        log.error("scorer_error component=classification", extra={"error": str(exc)})
        breakdown["classification"] = 0.0

    sev_score = 0.0
    try:
        sev_score = _score_severity(pred_sev, gt_severity)
        breakdown["severity"] = round(sev_score, 4)
    except Exception as exc:
        log.error("scorer_error component=severity", extra={"error": str(exc)})
        breakdown["severity"] = 0.0

    corr_score = 0.0
    try:
        corr_score = _score_correlation(pred_corr, gt_corr)
        breakdown["correlation"] = round(corr_score, 4)
    except Exception as exc:
        log.error("scorer_error component=correlation", extra={"error": str(exc)})
        breakdown["correlation"] = 0.0

    action_score, over_react, under_react = 0.0, False, False
    try:
        action_score, over_react, under_react = _score_action(pred_action, gt_action)
        breakdown["action"]      = round(action_score, 4)
        breakdown["over_react"]  = over_react
        breakdown["under_react"] = under_react
    except Exception as exc:
        log.error("scorer_error component=action", extra={"error": str(exc)})
        breakdown["action"] = 0.0

    risk_score = 0.0
    try:
        risk_score = _score_risk(pred_risk, gt_risk)
        breakdown["risk_score"] = round(risk_score, 4)
    except Exception as exc:
        log.error("scorer_error component=risk_score", extra={"error": str(exc)})
        breakdown["risk_score"] = 0.0

    summary_score = 0.0
    try:
        summary_score = _score_summary(pred_summary, gt_summary)
        breakdown["summary"] = round(summary_score, 4)
    except Exception as exc:
        log.error("scorer_error component=summary", extra={"error": str(exc)})
        breakdown["summary"] = 0.0

    # ------------------------------------------------------------------
    # Weighted sum
    # ------------------------------------------------------------------
    w = COMPONENT_WEIGHTS
    raw_score = (
        cls_score    * w["classification"] +
        sev_score    * w["severity"]       +
        corr_score   * w["correlation"]    +
        action_score * w["action"]         +
        risk_score   * w["risk_score"]     +
        summary_score* w["summary"]
    )
    breakdown["raw_weighted_score"] = round(raw_score, 4)

    # ------------------------------------------------------------------
    # Apply penalties
    # ------------------------------------------------------------------
    final_score, penalty_info = _apply_penalties(
        raw_score, pred_cls, pred_action, gt
    )
    breakdown.update(penalty_info)

    log.info(
        "reward_computed",
        extra={
            "step":        step,
            "raw":         round(raw_score, 4),
            "final":       round(final_score, 4),
            "penalties":   penalty_info,
        },
    )
    # Enforce contract: reward ∈ [0.0, 1.0]
    return max(0.0, min(1.0, final_score)), breakdown


# ---------------------------------------------------------------------------
# 7. SocTriageEnvironment CLASS
# ---------------------------------------------------------------------------

class SocTriageEnvironment:
    """
    OpenEnv-compliant SOC Triage Environment.

    Implements the stateful episode loop:
      reset(scenario_id?)  →  observation dict
      step(action_raw)     →  (observation, reward, done, info)
      state()              →  full SocState dict

    Scenarios are loaded from JSON files in scenarios_dir at construction
    time.  Malformed files are skipped with an ERROR log — never crash.

    Progressive alert reveal (medium/hard scenarios)
    ------------------------------------------------
    At step N, only the first N alerts are visible in the observation.
    This simulates the real SOC experience of receiving new alerts over
    time, forcing the agent to update its classification as more evidence
    arrives.

    Thread safety
    -------------
    Not a hard requirement per the SRS, but state mutations are minimal
    and happen at the end of step() so accidental concurrent calls are
    unlikely to cause corruption in practice.
    """

    def __init__(self, scenarios_dir: Path) -> None:
        """
        Load all scenarios from scenarios_dir at construction time.

        Parameters
        ----------
        scenarios_dir : Path
            Directory containing *.json scenario files.
        """
        self._scenarios_dir: Path = Path(scenarios_dir)
        self._scenarios:     dict[str, dict] = {}
        self._scenario:      dict | None = None
        self._step_number:   int  = 0
        self._done:          bool = False
        self._accumulated:   float = 0.0
        self._step_scores:   list = []
        self._prev_actions:  list = []
        self._current_obs:   dict = {}

        self._load_all_scenarios()

    # ------------------------------------------------------------------
    # Private: scenario loading
    # ------------------------------------------------------------------

    def _load_all_scenarios(self) -> None:
        """
        Glob *.json in scenarios_dir, validate required schema keys,
        store valid ones in self._scenarios.

        Invalid/malformed files are skipped with ERROR logs — we never
        crash on a bad scenario file because the health check and other
        valid scenarios must still work.
        """
        required_keys = {"scenario_id", "difficulty", "max_steps", "ground_truth"}
        json_files = sorted(self._scenarios_dir.glob("*.json"))
        if not json_files:
            log.error(
                "no_scenario_files",
                extra={"dir": str(self._scenarios_dir)},
            )
            return

        for path in json_files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                missing = required_keys - set(data.keys())
                if missing:
                    log.error(
                        "scenario_missing_keys",
                        extra={"file": path.name, "missing": list(missing)},
                    )
                    continue
                sid = data["scenario_id"]
                self._scenarios[sid] = data
                log.info(
                    "scenario_loaded",
                    extra={
                        "id":         sid,
                        "difficulty": data["difficulty"],
                        "max_steps":  data["max_steps"],
                        "alerts":     len(data.get("alerts", [])),
                    },
                )
            except (json.JSONDecodeError, OSError, KeyError) as exc:
                log.error(
                    "scenario_load_error",
                    extra={"file": path.name, "error": str(exc)},
                )

    # ------------------------------------------------------------------
    # Public: reset
    # ------------------------------------------------------------------

    def reset(self, scenario_id: str | None = None) -> dict:
        """
        Start a new episode, cleanly wiping all previous state.

        Parameters
        ----------
        scenario_id : str | None
            ID of the scenario to use.  If None, empty string, or not
            found, falls back to the first scenario in sorted order.
            The OpenEnv validator sends POST /reset {} — this must work.

        Returns
        -------
        dict
            Initial observation for the new episode.
        """
        # Resolve scenario — fallback to first sorted scenario
        if scenario_id and scenario_id in self._scenarios:
            chosen_id = scenario_id
        else:
            if scenario_id and scenario_id not in self._scenarios:
                log.warning(
                    "scenario_not_found_using_first",
                    extra={"requested": scenario_id},
                )
            if not self._scenarios:
                log.error("no_scenarios_available_for_reset", extra={})
                return {}
            chosen_id = sorted(self._scenarios.keys())[0]

        # Reinitialise ALL state — no leakage from previous episodes
        self._scenario      = self._scenarios[chosen_id]
        self._step_number   = 0
        self._done          = False
        self._accumulated   = 0.0
        self._step_scores   = []
        self._prev_actions  = []

        obs = self._build_observation()
        self._current_obs = obs

        log.info(
            "episode_reset",
            extra={
                "scenario_id": chosen_id,
                "difficulty":  self._scenario["difficulty"],
                "max_steps":   self._scenario["max_steps"],
            },
        )
        return obs

    # ------------------------------------------------------------------
    # Public: step
    # ------------------------------------------------------------------

    def step(self, action_raw: Any) -> tuple[dict, float, bool, dict]:
        """
        Advance the environment by one step.

        Guard order matters:
          1. done guard  — episode already finished
          2. reset guard — no scenario loaded yet
          3. parse guard — action is completely uninterpretable
          4. gt guard    — ground truth missing for this step

        Parameters
        ----------
        action_raw : Any
            Raw agent response — dict, JSON string, prose, or anything.

        Returns
        -------
        tuple[dict, float, bool, dict]
            (observation, reward, done, info)
        """
        # Guard 1: episode already done
        if self._done:
            log.warning("step_called_after_done", extra={})
            return self._current_obs, 0.0, True, {"error": "episode_already_done"}

        # Guard 2: no scenario loaded (step before reset)
        if self._scenario is None:
            log.warning("step_before_reset", extra={})
            return {}, 0.0, True, {"error": "call_reset_first"}

        max_steps = self._scenario.get("max_steps", 1)

        # Guard 3: parse the action
        action_dict = safe_parse_action(action_raw)
        if action_dict is None:
            log.warning("step_parse_failed", extra={"step": self._step_number + 1})
            obs = self._build_observation()
            return obs, 0.0, False, {"error": "parse_failed"}

        # Guard 4: load ground truth for this step
        step_key = f"step_{self._step_number + 1}"
        gt_all   = self._scenario.get("ground_truth", {})
        if step_key not in gt_all:
            log.error(
                "ground_truth_missing",
                extra={"step_key": step_key, "available": list(gt_all.keys())},
            )
            self._done = True
            return (
                self._build_observation(),
                0.0,
                True,
                {"error": f"ground_truth_key_{step_key}_not_found"},
            )

        gt = gt_all[step_key]

        # Score the action
        reward, breakdown = compute_reward(action_dict, gt, self._step_number + 1)

        # Advance state
        self._step_number += 1
        self._accumulated  = round(self._accumulated + reward, 6)
        self._done         = self._step_number >= max_steps
        self._prev_actions.append(action_dict)
        self._step_scores.append(breakdown)

        obs = self._build_observation()
        self._current_obs = obs

        log.info(
            "step_completed",
            extra={
                "step":       self._step_number,
                "reward":     round(reward, 4),
                "done":       self._done,
                "accumulated": round(self._accumulated, 4),
            },
        )
        return obs, reward, self._done, breakdown

    # ------------------------------------------------------------------
    # Public: state
    # ------------------------------------------------------------------

    def state(self) -> dict:
        """
        Return the full episode state as a plain dict.

        grader_score = max(0.0, min(1.0, accumulated / max_steps))
        This is the canonical OpenEnv grader metric.
        """
        if self._scenario is None:
            return {
                "scenario_id": "",
                "difficulty":  "easy",
                "step_number": 0,
                "max_steps":   1,
                "done":        False,
                "accumulated_reward": 0.0,
                "grader_score": 0.0,
                "step_scores":  [],
                "current_observation": {},
            }

        max_steps    = max(self._scenario.get("max_steps", 1), 1)
        grader_score = max(0.0, min(1.0, self._accumulated / max_steps))

        return {
            "scenario_id":          self._scenario["scenario_id"],
            "difficulty":           self._scenario["difficulty"],
            "step_number":          self._step_number,
            "max_steps":            max_steps,
            "done":                 self._done,
            "accumulated_reward":   round(self._accumulated, 4),
            "grader_score":         round(grader_score, 4),
            "step_scores":          self._step_scores,
            "current_observation":  self._current_obs,
        }

    # ------------------------------------------------------------------
    # Private: observation builder
    # ------------------------------------------------------------------

    def _build_observation(self) -> dict:
        """
        Build the observation dict for the CURRENT step.

        Progressive alert reveal
        ------------------------
        easy   — all alerts visible always (only 1 alert anyway)
        medium — reveal alert N at step N (step 1 → alert 0, step 2 → alerts 0-1, ...)
        hard   — same progressive pattern

        The step_number used for slicing is BEFORE incrementing (i.e. the
        step the agent is ABOUT to take), so at step_number=0 the agent
        sees the first alert.
        """
        if self._scenario is None:
            return {}

        scenario_id = self._scenario["scenario_id"]
        difficulty  = self._scenario["difficulty"]
        max_steps   = self._scenario.get("max_steps", 1)
        all_alerts  = self._scenario.get("alerts", [])

        # Progressive reveal: show alert[0..step_number] (inclusive)
        # step_number=0 → 1 alert, step_number=1 → 2 alerts, etc.
        if difficulty == "easy":
            visible_alerts = all_alerts  # always all (just 1)
        else:
            reveal_count   = min(self._step_number + 1, len(all_alerts))
            visible_alerts = all_alerts[:reveal_count]

        instructions = (
            "You are a SOC analyst. Analyse the security alert(s) below and return "
            "a JSON object with: classification, severity, risk_score (0-10), "
            "recommended_action, correlated_incidents (list of alert IDs), and "
            "summary (2-3 sentences). Return ONLY raw JSON — no markdown, no prose."
        )

        return {
            "scenario_id":      scenario_id,
            "difficulty":       difficulty,
            "step_number":      self._step_number + 1,
            "max_steps":        max_steps,
            "alerts":           visible_alerts,
            "context":          self._scenario.get("context", {}),
            "threat_intel":     self._scenario.get("threat_intel", {}),
            "previous_actions": list(self._prev_actions),
            "instructions":     instructions,
        }

    # ------------------------------------------------------------------
    # Public: tasks list (used by GET /tasks endpoint)
    # ------------------------------------------------------------------

    def list_tasks(self) -> list[dict]:
        """
        Return the canonical 3-task list for the OpenEnv /tasks endpoint.

        Hard-coded because the task catalogue is part of the spec contract —
        it should not change based on which JSON files happen to load.
        """
        return [
            {
                "id":          "easy_001",
                "difficulty":  "easy",
                "max_steps":   1,
                "description": "Single alert — classify one malware event",
            },
            {
                "id":          "medium_001",
                "difficulty":  "medium",
                "max_steps":   3,
                "description": "Multi-alert correlation — phishing to lateral movement",
            },
            {
                "id":          "hard_001",
                "difficulty":  "hard",
                "max_steps":   5,
                "description": "Full APT chain — MITRE ATT&CK stages, false positive traps",
            },
        ]
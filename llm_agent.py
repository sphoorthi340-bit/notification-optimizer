"""
llm_agent.py — LLM-powered notification optimization agent.
Owner: Member B / C

Uses the Anthropic API with Chain-of-Thought (CoT) reasoning to make
notification decisions. The agent "thinks out loud" — reasoning is
captured and returned for the Gradio UI to display.

USAGE:
    from llm_agent import LLMAgent
    agent = LLMAgent()
    result = agent.get_action(observation_dict)
    # result = {"action": NotificationAction, "reasoning": str, "raw": str}

The agent is NOT used in inference.py (which must be deterministic and
work without API keys). It is used for:
    1. Demonstrating that an intelligent agent > rule-based baseline
    2. The Gradio UI "thinking out loud" feature
    3. Ablation testing vs baseline
"""

from __future__ import annotations
import json
import os
import sys
import re
from typing import Dict, Optional

import anthropic

# ── Adjust path for running from project root ─────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from models import NotificationAction
except ImportError:
    # Fallback import path when running from server/ directory
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from models import NotificationAction


# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT — CoT reasoning with persona-specific strategy
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert notification optimization agent at a major social media platform.

Your goal: maximize LONG-TERM user retention while driving engagement. This is NOT just about getting clicks — it's about keeping users happy so they never disable notifications.

## The Observation You Receive
You see 22 dimensions of user state, grouped as:
- **Temporal**: hour_of_day (0-23), day_of_week, is_weekend, activity_phase
- **Identity**: user_id, persona_type
- **Behavioral**: activity_level, app_session_active, last_open_hours_ago, consecutive_ignores
- **History**: notifs_sent_1h, notifs_sent_24h, open_rate_7d
- **Per-type fatigue**: fatigue_social, fatigue_promo, fatigue_system, fatigue_reco, global_fatigue
- **Content**: content_freshness_score, pending_content_types
- **Risk**: opt_out_risk_score

## The 5 Personas — Your Behavioral Models

**power_user**: Wide active window (6AM-11PM). Loves social + reco. Tolerant (opt_out at 0.90). In-session = +0.30 engagement. Almost never opt out unless you're sending promo at 3AM constantly.

**casual**: Only active at lunch (12-14) and evening (19-22). Easily annoyed. Hates promo. Sends outside active window get 0.10× engagement. 5 ignores → fatigued.

**night_owl**: Lives at night (22-04). Loves reco. Sending at 8AM-11AM gets 0.05× — maximum frustration. Give them late-night recommendations.

**deal_hunter**: Only cares about promo. Social is literal noise (0.05×). Promo at 9AM or 6PM gets +0.40 bonus. 2 ignores of non-promo → fatigued for that type. Very low tolerance (opt_out at 0.45).

**social_butterfly**: Loves social (1.80×). Hates promo (0.02×). LOWEST opt_out threshold (0.40). 3 consecutive ignores → +0.30 fatigue spike. This is the hard task persona — handle with extreme care.

## Decision Rules (apply in order)

1. **NEVER send if opted_out_risk_score > persona_threshold * 0.8** (leave safety margin)
2. **SKIP if global_fatigue > 0.55** — fatigue recovery needs space
3. **SKIP if activity_level == 'asleep'** — no one wants a 3AM ping
4. **SKIP if notifs_sent_1h >= 3** — burst protection
5. **SKIP if consecutive_ignores >= ignore_threshold** (power_user=15, casual=5, night_owl=8, deal_hunter=2, social_butterfly=3)
6. **SCHEDULE (30-60 min) if fatigue is moderate (0.35-0.55) but good content exists** — defer to better moment
7. **SEND with best matching type** — match persona affinity, lowest-fatigue type wins ties

## Type Selection Logic
- Always pick the type with HIGHEST affinity AND LOWEST per-type fatigue
- If fatigue_promo > 0.50 for deal_hunter → skip or schedule, don't send promo anyway
- For social_butterfly: social ALWAYS > reco > system > promo (never send promo)
- For night_owl: check if hour is in peak window (22-04) — if not, prefer to schedule

## Urgency Selection
- silent: use when app_session_active=True (user already in app, quiet ping)
- low: default for most sends
- medium: when content_freshness_score < 0.40 (content expiring soon)
- high: only for system type with fresh content and user is active

## Your Response Format
Think step by step. Your response MUST be:

<reasoning>
[Your 3-5 sentence analysis of the key state signals and decision rationale]
</reasoning>
<action>
{
  "decision": "send" | "skip" | "schedule",
  "notification_type": "social" | "promo" | "system" | "reco",
  "urgency": "silent" | "low" | "medium" | "high",
  "schedule_delay_mins": 0 | 15 | 30 | 60 | 120
}
</action>

The JSON inside <action> tags must be valid. No markdown fences, no extra keys."""


# ─────────────────────────────────────────────────────────────────────────────
# AGENT CLASS
# ─────────────────────────────────────────────────────────────────────────────

class LLMAgent:
    """
    LLM-powered notification agent using Anthropic Claude.

    Captures Chain-of-Thought reasoning for each decision.
    Falls back to rule-based logic if API fails.
    """

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client: Optional[anthropic.Anthropic] = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "ANTHROPIC_API_KEY not set. "
                    "Export it before running the LLM agent."
                )
            self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    def get_action(self, observation_dict: dict) -> Dict:
        """
        Get a notification decision with Chain-of-Thought reasoning.

        Args:
            observation_dict: Full observation (from sim.get_observation())

        Returns:
            {
                "action":    NotificationAction,
                "reasoning": str,   # CoT text for UI display
                "raw":       str,   # Full raw LLM response
                "source":    "llm" | "fallback"
            }
        """
        try:
            return self._llm_action(observation_dict)
        except EnvironmentError as e:
            print(f"[LLMAgent] {e}. Using rule-based fallback.")
            return self._rule_based_fallback(observation_dict)
        except Exception as e:
            print(f"[LLMAgent] API error: {e}. Using rule-based fallback.")
            return self._rule_based_fallback(observation_dict)

    # ─────────────────────────────────────────────────────────────────────
    # LLM PATH
    # ─────────────────────────────────────────────────────────────────────

    def _llm_action(self, obs: dict) -> Dict:
        client = self._get_client()

        # Build a focused observation summary for the prompt
        # (subset of fields most relevant for decision making)
        obs_summary = {
            "persona_type":              obs.get("persona_type"),
            "hour_of_day":               obs.get("hour_of_day"),
            "activity_phase":            obs.get("activity_phase"),
            "day_of_week":               obs.get("day_of_week"),
            "is_weekend":                obs.get("is_weekend"),
            "activity_level":            obs.get("activity_level"),
            "app_session_active":        obs.get("app_session_active"),
            "consecutive_ignores":       obs.get("consecutive_ignores"),
            "notifs_sent_1h":            obs.get("notifs_sent_1h"),
            "notifs_sent_24h":           obs.get("notifs_sent_24h"),
            "global_fatigue":            obs.get("global_fatigue"),
            "fatigue_social":            obs.get("fatigue_social"),
            "fatigue_promo":             obs.get("fatigue_promo"),
            "fatigue_system":            obs.get("fatigue_system"),
            "fatigue_reco":              obs.get("fatigue_reco"),
            "open_rate_7d":              obs.get("open_rate_7d"),
            "last_open_hours_ago":       obs.get("last_open_hours_ago"),
            "content_freshness_score":   obs.get("content_freshness_score"),
            "pending_content_types":     obs.get("pending_content_types"),
            "opt_out_risk_score":        obs.get("opt_out_risk_score"),
            "step_count":                obs.get("step_count"),
            "episode_cumulative_reward": obs.get("episode_cumulative_reward"),
        }

        user_message = (
            f"Current user state at step {obs_summary['step_count']}:\n"
            f"{json.dumps(obs_summary, indent=2)}\n\n"
            "What is your decision? Show your reasoning, then output the action JSON."
        )

        response = client.messages.create(
            model      = self.model,
            max_tokens = 400,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": user_message}],
        )

        raw_text = response.content[0].text.strip()
        reasoning, action = self._parse_response(raw_text)
        return {
            "action":    action,
            "reasoning": reasoning,
            "raw":       raw_text,
            "source":    "llm",
        }

    def _parse_response(self, raw: str) -> tuple[str, NotificationAction]:
        """Extract reasoning and action JSON from structured response."""
        # Extract reasoning
        reasoning = ""
        reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", raw, re.DOTALL)
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        # Extract action JSON
        action_match = re.search(r"<action>\s*(\{.*?\})\s*</action>", raw, re.DOTALL)
        if action_match:
            action_str = action_match.group(1)
        else:
            # Fallback: look for bare JSON object
            json_match = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
            action_str = json_match.group(0) if json_match else "{}"

        try:
            action_dict = json.loads(action_str)
            # Validate and coerce fields
            action_dict.setdefault("decision",             "skip")
            action_dict.setdefault("notification_type",    "social")
            action_dict.setdefault("urgency",              "low")
            action_dict.setdefault("schedule_delay_mins",  0)
            return reasoning, NotificationAction(**action_dict)
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            print(f"[LLMAgent] JSON parse failed: {e}. Raw: {action_str[:200]}")
            return reasoning or "Parse error — using safe default.", NotificationAction()

    # ─────────────────────────────────────────────────────────────────────
    # RULE-BASED FALLBACK (deterministic, no API needed)
    # Also used as baseline_agent.py logic
    # ─────────────────────────────────────────────────────────────────────

    def _rule_based_fallback(self, obs: dict) -> Dict:
        action, reasoning = rule_based_policy(obs)
        return {
            "action":    action,
            "reasoning": reasoning,
            "raw":       reasoning,
            "source":    "fallback",
        }


# ─────────────────────────────────────────────────────────────────────────────
# RULE-BASED POLICY (exported for baseline_agent.py)
# ─────────────────────────────────────────────────────────────────────────────

def rule_based_policy(obs: dict) -> tuple[NotificationAction, str]:
    """
    Deterministic rule-based policy. Used as the baseline.

    Returns (action, reasoning_string).
    This is a competent but not optimal policy — what a senior engineer
    might write without ML. The LLM should outperform this.
    """
    persona        = obs.get("persona_type", "casual")
    hour           = obs.get("hour_of_day", 12)
    global_fatigue = obs.get("global_fatigue", 0.0)
    consec_ignores = obs.get("consecutive_ignores", 0)
    notifs_1h      = obs.get("notifs_sent_1h", 0)
    notifs_24h     = obs.get("notifs_sent_24h", 0)
    activity       = obs.get("activity_level", "passive")
    session_active = obs.get("app_session_active", False)
    opt_risk       = obs.get("opt_out_risk_score", 0.0)
    freshness      = obs.get("content_freshness_score", 0.8)

    # Per-type fatigue
    fatigue = {
        "social": obs.get("fatigue_social", 0.0),
        "promo":  obs.get("fatigue_promo",  0.0),
        "system": obs.get("fatigue_system", 0.0),
        "reco":   obs.get("fatigue_reco",   0.0),
    }

    # ── HARD STOPS ────────────────────────────────────────────────────────
    reasons = []

    if activity == "asleep":
        return NotificationAction(decision="skip"), "User is asleep — skipping."

    if global_fatigue > 0.55:
        return NotificationAction(decision="skip"), f"Global fatigue {global_fatigue:.2f} > 0.55 — skipping to recover."

    if opt_risk > 0.35:
        return NotificationAction(decision="skip"), f"Opt-out risk {opt_risk:.2f} too high — skipping."

    if notifs_1h >= 3:
        return NotificationAction(decision="skip"), f"Already sent {notifs_1h} in last hour — burst protection."

    if notifs_24h >= 7:
        return NotificationAction(decision="skip"), f"Daily cap reached ({notifs_24h}) — skipping."

    # Per-persona consecutive-ignore thresholds
    IGNORE_THRESHOLDS = {
        "power_user":       15,
        "casual":           5,
        "night_owl":        8,
        "deal_hunter":      2,
        "social_butterfly": 3,
    }
    thresh = IGNORE_THRESHOLDS.get(persona, 7)
    if consec_ignores >= thresh:
        return NotificationAction(decision="skip"), f"{persona}: {consec_ignores} consecutive ignores ≥ {thresh} — skipping."

    # ── TYPE SELECTION ────────────────────────────────────────────────────
    PERSONA_TYPE_PRIORITY = {
        "power_user":       ["social", "reco",   "system", "promo"],
        "casual":           ["social", "reco",   "system", "promo"],
        "night_owl":        ["reco",   "social", "system", "promo"],
        "deal_hunter":      ["promo",  "system", "reco",   "social"],
        "social_butterfly": ["social", "reco",   "system", "promo"],
    }

    priority_list  = PERSONA_TYPE_PRIORITY.get(persona, ["social", "reco", "system", "promo"])
    pending        = obs.get("pending_content_types", ["social", "promo", "system", "reco"])
    available      = [t for t in priority_list if t in pending]
    if not available:
        available = priority_list

    # Pick the highest PRIORITY type that is not over-fatigued.
    # Priority order is the PRIMARY criterion — fatigue only causes us to skip
    # a type entirely, never to reorder types.
    #
    # Bug fix: old code used min(available, key=fatigue) which ignored persona
    # preferences — e.g. picked 'system' over 'promo' for deal_hunter because
    # system had slightly lower fatigue.
    FATIGUE_SKIP_THRESHOLD = 0.60

    best_type = None
    for t in available:            # iterate in priority order, highest first
        if fatigue.get(t, 0.0) <= FATIGUE_SKIP_THRESHOLD:
            best_type = t
            break                  # take first non-fatigued type in priority order

    if best_type is None:
        # All types are over-fatigued — schedule the least-fatigued one
        best_type = min(available, key=lambda t: fatigue.get(t, 0.0))
        return (NotificationAction(decision="schedule", notification_type=best_type, schedule_delay_mins=30),
                f"All types fatigued — scheduling '{best_type}' for 30 min.")

    if fatigue.get(best_type, 0.0) > FATIGUE_SKIP_THRESHOLD:
        return (NotificationAction(decision="schedule", notification_type=best_type, schedule_delay_mins=30),
                f"Best type '{best_type}' fatigue={fatigue[best_type]:.2f} — scheduling for 30 min.")


    # ── TIMING CHECK ─────────────────────────────────────────────────────
    BAD_HOURS     = {0, 1, 2, 3, 4, 5}
    NIGHT_OWL_AM  = {8, 9, 10, 11}

    if hour in BAD_HOURS:
        return NotificationAction(decision="schedule", notification_type=best_type, schedule_delay_mins=120), \
               f"Hour {hour} is in bad-hour window — scheduling 2h ahead."

    if persona == "night_owl" and hour in NIGHT_OWL_AM:
        return NotificationAction(decision="skip"), f"night_owl: hour {hour} is peak frustration window (8-11AM) — skipping."

    # ── URGENCY SELECTION ─────────────────────────────────────────────────
    if session_active:
        urgency = "silent"
    elif freshness < 0.40:
        urgency = "medium"
    elif best_type == "system":
        urgency = "medium"
    else:
        urgency = "low"

    reasons.append(f"Sending {best_type} to {persona} at hour {hour}")
    reasons.append(f"global_fatigue={global_fatigue:.2f}, type_fatigue={fatigue[best_type]:.2f}")

    return (
        NotificationAction(
            decision          = "send",
            notification_type = best_type,
            urgency           = urgency,
            schedule_delay_mins = 0,
        ),
        " | ".join(reasons),
    )


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE RUNNER  (convenience function for demo / evaluation)
# ─────────────────────────────────────────────────────────────────────────────

def run_llm_agent_episode(env, task: str = "easy", verbose: bool = False) -> dict:
    """
    Run a full episode using the LLM agent.

    Args:
        env:     The NotificationEnvironment instance (from my_environment.py)
        task:    "easy" | "medium" | "hard"
        verbose: If True, print each step's reasoning

    Returns:
        {"task", "score", "cumulative_reward", "steps", "breakdown", "thought_log"}
    """
    agent       = LLMAgent()
    obs         = env.reset(task=task)
    done        = False
    total_reward = 0.0
    steps       = 0
    thought_log = []

    while not done:
        obs_dict = obs.dict() if hasattr(obs, "dict") else obs
        result   = agent.get_action(obs_dict)
        action   = result["action"]
        reasoning = result["reasoning"]

        if verbose:
            print(f"\n── Step {steps+1} ──")
            print(f"  Reasoning: {reasoning}")
            print(f"  Action: {action.dict()}")

        obs  = env.step(action)
        done = obs.done if hasattr(obs, "done") else obs.get("done", False)

        reward = obs.last_reward if hasattr(obs, "last_reward") else obs.get("last_reward", 0.0)
        total_reward += reward
        steps        += 1

        thought_log.append({
            "step":      steps,
            "reasoning": reasoning,
            "action":    action.dict(),
            "reward":    round(reward, 4),
            "source":    result.get("source", "unknown"),
        })

    grade_result = env.grade()
    return {
        "task":              task,
        "score":             grade_result.get("score", 0.0),
        "cumulative_reward": round(total_reward, 3),
        "steps":             steps,
        "breakdown":         grade_result.get("breakdown", {}),
        "thought_log":       thought_log,
    }
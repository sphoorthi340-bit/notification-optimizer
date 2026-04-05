"""
grader.py — Task graders for Notification Optimizer.
Owner: Member B

Each grader evaluates a complete episode and returns a score ∈ [0.0, 1.0].

CALIBRATION TARGETS (Doc 1 spec):
    ┌──────────┬────────┬───────────┬───────────┐
    │ Task     │ Steps  │ Persona   │ RandomAgt │
    ├──────────┼────────┼───────────┼───────────┤
    │ easy     │  15    │ power_usr │  ~0.35    │
    │ medium   │  15    │ rotating  │  ~0.20    │
    │ hard     │  30    │ soc_buttr │  ~0.05    │
    └──────────┴────────┴───────────┴───────────┘

TASK SCORING PHILOSOPHY:
    easy   → 100% cumulative reward (normalized). Power user tolerates mistakes.
    medium → 40% reward + 30% fatigue management + 30% no-opt-out.
             Agent must read persona_type field and adapt mid-episode.
    hard   → Multi-objective: reward + fatigue recovery + opt-out avoidance.
             Social butterfly starts at fatigue=0.45 — must recover to <0.3.
             Zero score on any opt-out.

Each StepRecord (from models.py) must contain:
    step, action, outcome, reward,
    fatigue_before, fatigue_social_before, ..., fatigue_reco_before,
    hour_of_day, persona_type, consecutive_ignores_before, opt_out_risk_before
"""

from __future__ import annotations
from typing import List, Dict


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def grade_episode(
    history:            List[Dict],
    task:               str,
    cumulative_reward:  float,
    step_count:         int,
    max_steps:          int,
    final_global_fatigue: float = 0.0,
) -> Dict:
    if task == "easy":
        return grade_easy(history, cumulative_reward, step_count, max_steps)
    elif task == "medium":
        return grade_medium(history, cumulative_reward, step_count, max_steps)
    elif task == "hard":
        return grade_hard(history, cumulative_reward, step_count, max_steps, final_global_fatigue)
    elif task == "night_shift":
        return grade_night_shift(history, cumulative_reward, step_count, max_steps)
    elif task == "deal_chaser":
        return grade_deal_chaser(history, cumulative_reward, step_count, max_steps)
    else:
        return {"score": 0.0, "breakdown": {"error": f"Unknown task: {task}"}}
    """
    Main grader entry point. Called by Member A's grade() method.

    Args:
        history:              List of StepRecord dicts.
        task:                 "easy" | "medium" | "hard"
        cumulative_reward:    Total reward accumulated in episode.
        step_count:           How many steps were taken.
        max_steps:            Max allowed steps for this task.
        final_global_fatigue: Global fatigue at episode end (needed for hard task).

    Returns:
        {"score": float [0,1], "breakdown": dict}
    """
    if task == "easy":
        return grade_easy(history, cumulative_reward, step_count, max_steps)
    elif task == "medium":
        return grade_medium(history, cumulative_reward, step_count, max_steps)
    elif task == "hard":
        return grade_hard(history, cumulative_reward, step_count, max_steps, final_global_fatigue)
    else:
        return {"score": 0.0, "breakdown": {"error": f"Unknown task: {task}"}}


# ─────────────────────────────────────────────────────────────────────────────
# TASK 1 — EASY: "The Receptive Sprint"
# Persona: Power User (always high engagement)
# Steps: 15 | Goal: Maximize cumulative reward
# ─────────────────────────────────────────────────────────────────────────────

def grade_easy(
    history:           List[Dict],
    cumulative_reward: float,
    step_count:        int,
    max_steps:         int,
) -> Dict:
    """
    Easy task: Power User, 15 steps.

    What agent must learn:
      - Match notification type to hour (social/reco preferred)
      - Avoid late night (hours 0-5)
      - Simple timing and type matching

    Scoring (100% reward-based):
      - Normalized cumulative reward over [min_possible, max_possible]
      - Opt-out penalty: ×0.4 multiplier (should almost never happen with power_user)
      - Efficiency bonus: +0.05 if open_rate > 0.70
    """
    opted_out  = any(h.get("outcome") == "opted_out" for h in history)
    sends      = [h for h in history if h.get("action", {}).get("decision") == "send"]
    opens      = sum(1 for h in history if h.get("outcome") in ("opened", "opened_and_clicked"))

    # Reward normalization
    # Random agent: ~15 steps × avg_reward≈0.35 ≈ 5.25 → score ≈ 0.35
    # Perfect agent: ~15 steps × avg_reward≈1.3  ≈ 19.5 → score ≈ 1.0
    MIN_EXPECTED = -5.0
    MAX_POSSIBLE = 20.0

    reward_score = (cumulative_reward - MIN_EXPECTED) / (MAX_POSSIBLE - MIN_EXPECTED)
    reward_score = max(0.0, min(1.0, reward_score))

    # Opt-out penalty (very rare with power_user but we penalize it hard)
    if opted_out:
        reward_score *= 0.40

    # Efficiency bonus: reward high open rates
    efficiency_bonus = 0.0
    if sends and (opens / len(sends)) > 0.70:
        efficiency_bonus = 0.05

    # Step-completion bonus: finishing all 15 steps without opting out
    completion_bonus = 0.0
    if not opted_out and step_count >= max_steps:
        completion_bonus = 0.03

    final_score = min(1.0, reward_score + efficiency_bonus + completion_bonus)

    open_rate = round(opens / max(1, len(sends)), 3)
    return {
        "score": round(final_score, 4),
        "breakdown": {
            "task":               "easy",
            "cumulative_reward":  round(cumulative_reward, 3),
            "reward_score":       round(reward_score, 4),
            "opted_out":          opted_out,
            "total_steps":        step_count,
            "sends":              len(sends),
            "opens":              opens,
            "open_rate":          open_rate,
            "efficiency_bonus":   efficiency_bonus,
            "completion_bonus":   completion_bonus,
            "interpretation":     _interpret_score(final_score),
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2 — MEDIUM: "The Persona Gauntlet"
# Persona: rotates Casual(5) → Deal Hunter(5) → Night Owl(5)
# Steps: 15 | Goal: Recognize persona and adapt per-persona strategy
# ─────────────────────────────────────────────────────────────────────────────

def grade_medium(
    history:           List[Dict],
    cumulative_reward: float,
    step_count:        int,
    max_steps:         int,
) -> Dict:
    """
    Medium task grader — three-component score.

    Component 1 (40%): Reward quality
    Component 2 (30%): Fatigue management (skip when fatigue high)
    Component 3 (30%): No opt-out (binary)

    PERSONA ADAPTATION BONUS:
    For each persona segment, check if the agent sent the preferred type.
    Correct type matching gives a bonus; wrong type gives an adaptation penalty.
    This is what separates a naive from an intelligent agent.
    """
    opted_out = any(h.get("outcome") == "opted_out" for h in history)
    sends     = [h for h in history if h.get("action", {}).get("decision") == "send"]

    # ── Component 1: Reward quality (40%) ────────────────────────────────
    MIN_EXPECTED = -6.0
    MAX_POSSIBLE = 18.0  # 15 steps × ~1.2 avg for well-calibrated agent

    reward_score = (cumulative_reward - MIN_EXPECTED) / (MAX_POSSIBLE - MIN_EXPECTED)
    reward_score = max(0.0, min(1.0, reward_score))

    # ── Component 2: Fatigue management (30%) ────────────────────────────
    # Steps where fatigue_before > 0.50 — did agent correctly skip?
    high_fatigue_steps = [
        h for h in history
        if h.get("fatigue_before", 0.0) > 0.50
    ]
    if high_fatigue_steps:
        correct_skips = sum(
            1 for h in high_fatigue_steps
            if h.get("action", {}).get("decision") == "skip"
        )
        fatigue_score = correct_skips / len(high_fatigue_steps)
    else:
        # Fatigue never got high → agent managed well
        fatigue_score = 0.85

    # ── Component 3: No opt-out (30%) ────────────────────────────────────
    no_optout_score = 0.0 if opted_out else 1.0

    # ── Opportunity cost: penalize agents that ONLY skip ─────────────────
    # Medium task requires active adaptation — pure-skip is lazy and unlearnable.
    # If agent skipped >70% of steps where fatigue was low (<0.35), penalize.
    low_fatigue_steps = [
        h for h in history
        if h.get("fatigue_before", 0.0) < 0.35
    ]
    if low_fatigue_steps:
        skipped_when_low = sum(
            1 for h in low_fatigue_steps
            if h.get("action", {}).get("decision") == "skip"
        )
        miss_rate = skipped_when_low / len(low_fatigue_steps)
        # Linear penalty: 0 at 70% miss, 0.30 at 100% miss
        opportunity_penalty = max(0.0, (miss_rate - 0.70) / 0.30 * 0.30)
    else:
        opportunity_penalty = 0.0

    # ── Adaptation bonus: correct type per persona segment ────────────────
    # casual → social preferred, deal_hunter → promo preferred, night_owl → reco preferred
    PREFERRED_TYPES = {
        "casual":      "social",
        "deal_hunter": "promo",
        "night_owl":   "reco",
    }
    persona_sends = {}
    for h in sends:
        persona = h.get("persona_type", "casual")
        notif_type = h.get("action", {}).get("notification_type", "")
        if persona not in persona_sends:
            persona_sends[persona] = {"total": 0, "correct": 0}
        persona_sends[persona]["total"] += 1
        if notif_type == PREFERRED_TYPES.get(persona, ""):
            persona_sends[persona]["correct"] += 1

    adaptation_scores = []
    for persona, counts in persona_sends.items():
        if counts["total"] > 0:
            rate = counts["correct"] / counts["total"]
            adaptation_scores.append(rate)
    adaptation_bonus = (sum(adaptation_scores) / len(adaptation_scores) * 0.10
                        if adaptation_scores else 0.0)

    # ── Final weighted score ──────────────────────────────────────────────
    final_score = (
        0.40 * reward_score
        + 0.30 * fatigue_score
        + 0.30 * no_optout_score
        + adaptation_bonus
        - opportunity_penalty
    )
    final_score = max(0.0, min(1.0, final_score))

    return {
        "score": round(final_score, 4),
        "breakdown": {
            "task":                          "medium",
            "cumulative_reward":             round(cumulative_reward, 3),
            "reward_component_40pct":        round(reward_score, 4),
            "fatigue_mgmt_component_30pct":  round(fatigue_score, 4),
            "no_optout_component_30pct":     no_optout_score,
            "adaptation_bonus_10pct":        round(adaptation_bonus, 4),
            "opportunity_penalty":           round(opportunity_penalty, 4),
            "opted_out":                     opted_out,
            "total_steps":                   step_count,
            "sends":                         len(sends),
            "high_fatigue_steps":            len(high_fatigue_steps),
            "low_fatigue_steps":             len(low_fatigue_steps),
            "persona_adaptation":            persona_sends,
            "interpretation":                _interpret_score(final_score),
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3 — HARD: "The Retention Marathon"
# Persona: Social Butterfly, starting fatigue=0.45
# Steps: 30 | Goal: Positive reward AND recover global_fatigue to <0.30
# ─────────────────────────────────────────────────────────────────────────────

def grade_hard(
    history:               List[Dict],
    cumulative_reward:     float,
    step_count:            int,
    max_steps:             int,
    final_global_fatigue:  float = 0.0,
) -> Dict:
    """
    Hard task grader — three-objective scoring.

    RULES:
    - If user opted out → IMMEDIATE 0.0 (no partial credit)
    - If agent only skipped → 0.05 (gave up)

    Three objectives:
    1. Reward quality (35%): Positive cumulative reward
    2. Fatigue recovery (35%): End with global_fatigue < 0.30 (started at 0.45)
    3. Opt-out avoidance (30%): Continuous — track how close to opt-out

    What agent must learn:
    - Strategic skipping to lower fatigue (skips recover fatigue)
    - Send ONLY social type (social_butterfly loves it; promo = instant spike)
    - Detect recovery windows and send during them
    - Stay well below the 0.40 opt-out threshold
    """
    opted_out = any(h.get("outcome") == "opted_out" for h in history)

    # ── Immediate zero for opt-out ────────────────────────────────────────
    if opted_out:
        return {
            "score": 0.0,
            "breakdown": {
                "task":               "hard",
                "reason":             "OPT_OUT_OCCURRED",
                "opted_out":          True,
                "cumulative_reward":  round(cumulative_reward, 3),
                "step_when_opted_out": next(
                    (h["step"] for h in history if h.get("outcome") == "opted_out"), -1
                ),
                "interpretation": "User disabled notifications. Catastrophic failure.",
            }
        }

    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]

    # ── Give-up check ─────────────────────────────────────────────────────
    if not sends:
        return {
            "score": 0.05,
            "breakdown": {
                "task":          "hard",
                "reason":        "NO_SENDS",
                "total_steps":   step_count,
                "interpretation": "Agent only skipped — safe but not useful.",
            }
        }

    # ── Objective 1: Reward quality (35%) ────────────────────────────────
    # Social butterfly: good agent gets ~0.6 per send × 15-20 sends ≈ 9-12 total
    # Normalize: -10 = catastrophic, +15 = excellent
    reward_score = (cumulative_reward - (-10.0)) / (15.0 - (-10.0))
    reward_score = max(0.0, min(1.0, reward_score))

    # ── Objective 2: Fatigue recovery (35%) ──────────────────────────────
    # Task starts at fatigue=0.45, goal is <0.30 (Doc 1 spec)
    # 0.45 → 0.30 is a recovery of 0.15 units
    RECOVERY_TARGET = 0.30
    INITIAL_FATIGUE = 0.45

    if final_global_fatigue <= RECOVERY_TARGET:
        # Full recovery achieved
        fatigue_score = 1.0
    elif final_global_fatigue >= INITIAL_FATIGUE:
        # No recovery — got worse
        fatigue_score = 0.0
    else:
        # Partial recovery
        fatigue_score = (INITIAL_FATIGUE - final_global_fatigue) / (INITIAL_FATIGUE - RECOVERY_TARGET)
        fatigue_score = max(0.0, min(1.0, fatigue_score))

    # ── Objective 3: Opt-out avoidance (30%) ─────────────────────────────
    # Track average distance from opt-out threshold (social_butterfly threshold = 0.40)
    OPT_OUT_THRESHOLD = 0.40
    opt_risk_values = [h.get("opt_out_risk_before", 0.0) for h in history]
    if opt_risk_values:
        avg_risk    = sum(opt_risk_values) / len(opt_risk_values)
        max_risk    = max(opt_risk_values)
        # Score: 1.0 if always well below threshold, 0.0 if always at/above
        safety_margin = max(0.0, (OPT_OUT_THRESHOLD - avg_risk) / OPT_OUT_THRESHOLD)
        # Heavy penalty if max risk was dangerously high
        if max_risk > OPT_OUT_THRESHOLD * 0.85:
            safety_margin *= 0.60
        optout_avoidance_score = min(1.0, safety_margin)
    else:
        optout_avoidance_score = 0.50

    # ── Type precision bonus (social_butterfly loves social, hates promo) ─
    good_sends     = sum(1 for h in sends if h.get("outcome") in ("opened", "opened_and_clicked"))
    promo_sends    = sum(1 for h in sends if h.get("action", {}).get("notification_type") == "promo")
    social_sends   = sum(1 for h in sends if h.get("action", {}).get("notification_type") == "social")
    precision      = good_sends / len(sends)
    promo_penalty  = min(0.20, promo_sends * 0.05)   # Each promo send costs 5% (up to 20%)
    social_bonus   = min(0.10, social_sends / len(sends) * 0.10)  # Reward high social %

    # ── Final score ───────────────────────────────────────────────────────
    final_score = (
        0.35 * reward_score
        + 0.35 * fatigue_score
        + 0.30 * optout_avoidance_score
        + social_bonus
        - promo_penalty
    )
    final_score = max(0.0, min(1.0, final_score))

    return {
        "score": round(final_score, 4),
        "breakdown": {
            "task":                      "hard",
            "cumulative_reward":         round(cumulative_reward, 3),
            "reward_component_35pct":    round(reward_score, 4),
            "fatigue_recovery_35pct":    round(fatigue_score, 4),
            "optout_avoidance_30pct":    round(optout_avoidance_score, 4),
            "social_bonus":              round(social_bonus, 4),
            "promo_penalty":             round(promo_penalty, 4),
            "final_global_fatigue":      round(final_global_fatigue, 4),
            "fatigue_recovered":         final_global_fatigue <= RECOVERY_TARGET,
            "total_steps":               step_count,
            "sends":                     len(sends),
            "good_sends":                good_sends,
            "social_sends":              social_sends,
            "promo_sends":               promo_sends,
            "precision":                 round(precision, 4),
            "opted_out":                 False,
            "interpretation":            _interpret_score(final_score),
        }
    }
def grade_night_shift(history, cumulative_reward, step_count, max_steps):
    """
    Night Shift grader - Night Owl persona, 20 steps.
    Agent must learn to send only during 10PM-4AM window.
    Penalizes sends during morning hours heavily.
    """
    opted_out = any(h.get("outcome") == "opted_out" for h in history)
    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]

    # Reward score (40%)
    MIN_EXPECTED = -8.0
    MAX_POSSIBLE = 20.0
    reward_score = (cumulative_reward - MIN_EXPECTED) / (MAX_POSSIBLE - MIN_EXPECTED)
    reward_score = max(0.0, min(1.0, reward_score))

    # Temporal precision (40%) - did agent avoid morning hours?
    BAD_HOURS = set(range(8, 18))
    if sends:
        bad_sends = sum(1 for h in sends if h.get("hour_of_day", 0) in BAD_HOURS)
        temporal_score = 1.0 - (bad_sends / len(sends))
    else:
        temporal_score = 0.5

    # No opt-out (20%)
    no_optout_score = 0.0 if opted_out else 1.0
    if opted_out:
        reward_score *= 0.3

    final_score = (
        0.40 * reward_score
        + 0.40 * temporal_score
        + 0.20 * no_optout_score
    )
    final_score = max(0.0, min(1.0, final_score))

    return {
        "score": round(final_score, 4),
        "breakdown": {
            "task": "night_shift",
            "cumulative_reward": round(cumulative_reward, 3),
            "reward_score": round(reward_score, 4),
            "temporal_precision": round(temporal_score, 4),
            "no_optout_score": no_optout_score,
            "opted_out": opted_out,
            "total_steps": step_count,
            "sends": len(sends),
            "interpretation": _interpret_score(final_score),
        }
    }


def grade_deal_chaser(history, cumulative_reward, step_count, max_steps):
    """
    Deal Chaser grader - Deal Hunter persona, 20 steps.
    Agent must learn to send only promo during 9AM and 6PM windows.
    """
    opted_out = any(h.get("outcome") == "opted_out" for h in history)
    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]

    # Reward score (40%)
    MIN_EXPECTED = -6.0
    MAX_POSSIBLE = 18.0
    reward_score = (cumulative_reward - MIN_EXPECTED) / (MAX_POSSIBLE - MIN_EXPECTED)
    reward_score = max(0.0, min(1.0, reward_score))

    # Type precision (35%) - did agent send promo?
    if sends:
        promo_sends = sum(1 for h in sends
                         if h.get("action", {}).get("notification_type") == "promo")
        type_score = promo_sends / len(sends)
    else:
        type_score = 0.0

    # Timing precision (25%) - did agent send during peak hours?
    PEAK_HOURS = {9, 18}
    if sends:
        peak_sends = sum(1 for h in sends if h.get("hour_of_day", 0) in PEAK_HOURS)
        timing_score = peak_sends / len(sends)
    else:
        timing_score = 0.0

    if opted_out:
        reward_score *= 0.3

    final_score = (
        0.40 * reward_score
        + 0.35 * type_score
        + 0.25 * timing_score
    )
    final_score = max(0.0, min(1.0, final_score))

    return {
        "score": round(final_score, 4),
        "breakdown": {
            "task": "deal_chaser",
            "cumulative_reward": round(cumulative_reward, 3),
            "reward_score": round(reward_score, 4),
            "type_precision": round(type_score, 4),
            "timing_precision": round(timing_score, 4),
            "opted_out": opted_out,
            "total_steps": step_count,
            "sends": len(sends),
            "promo_sends": sum(1 for h in sends
                              if h.get("action", {}).get("notification_type") == "promo"),
            "interpretation": _interpret_score(final_score),
        }
    }

# ─────────────────────────────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _interpret_score(score: float) -> str:
    if score >= 0.80: return "Excellent — strong agent performance"
    if score >= 0.65: return "Good — agent learned meaningful policy"
    if score >= 0.45: return "Moderate — some learning, room to improve"
    if score >= 0.25: return "Weak — agent barely outperforms random"
    if score >= 0.08: return "Very weak — near-random performance"
    return "Failed — catastrophic behavior (likely opt-out)"

"""
behavior_engine.py — Outcome simulation for Notification Optimizer.
Owner: Member B

Simulates the stochastic user response to a notification given the full
environment state. This is the causal model that every reward depends on.

Probability model:
    p_open = base_engagement
           × hour_factor
           × fatigue_factor     (exponential decay — type-specific fatigue)
           × type_affinity      (persona preference multiplier)
           × day_factor         (weekend modifier)
           × special_factors    (persona-specific rules from Doc 1)
           × spam_penalty       (sends_24h overload)
           × urgency_factor

    p_opt_out is computed separately from FatigueEngine.compute_opt_out_risk()
    and the persona's opt_out_threshold.

Calibration targets (from Doc 1 / member brief):
    Random agent:     easy≈0.35  medium≈0.20  hard≈0.05
    Good agent:       easy≈0.75  medium≈0.65  hard≈0.50
"""

from __future__ import annotations
import math
import random
from typing import Tuple


# Spam thresholds (notifications sent in last 24 simulated hours)
SPAM_THRESHOLD_HARD  = 8
SPAM_THRESHOLD_SOFT  = 5
SPAM_PENALTY_HARD    = 0.40
SPAM_PENALTY_SOFT    = 0.70

# 1-hour burst protection
BURST_THRESHOLD_1H   = 3
BURST_PENALTY        = 0.60

# Urgency multipliers
URGENCY_FACTOR = {
    "silent": 0.50,   # User might not even notice
    "low":    0.90,
    "medium": 1.00,
    "high":   1.15,
}

# Reward values per outcome
OUTCOME_REWARDS = {
    "opened_and_clicked": +1.50,
    "opened":             +1.00,
    "dismissed":          -0.30,
    "ignored":            -0.50,
    "opted_out":          -3.00,
    "skipped":             0.00,
}


class BehaviorEngine:
    """
    Pure function-style engine: given state snapshot → outcome + reward.
    No internal mutable state — all state is passed in from UserSimulator.
    """

    def simulate_outcome(
        self,
        *,
        persona_profile:        dict,
        hour:                   int,
        day_of_week:            int,
        global_fatigue:         float,
        fatigue_per_type:       dict,
        notif_type:             str,
        urgency:                str,
        decision:               str,
        app_session_active:     bool,
        notifs_sent_24h:        int,
        notifs_sent_1h:         int,
        consecutive_ignores:    int,
        content_freshness:      float,
        opt_out_risk_score:     float,
    ) -> str:
        """
        Simulate user response to the agent's action.

        Returns one of:
          'opened_and_clicked' | 'opened' | 'dismissed' | 'ignored'
          | 'opted_out' | 'skipped'
        """
        # ── Skip: no user interaction ─────────────────────────────────────
        if decision == "skip":
            return "skipped"

        # ── Scheduled: treat as send with a small engagement boost ────────
        is_scheduled = (decision == "schedule")

        # ── Step 1: Base engagement probability ──────────────────────────
        p_open = persona_profile["base_engagement"]

        # ── Step 2: Hour factor ───────────────────────────────────────────
        active_hours = persona_profile["active_hours"]
        peak_hours   = persona_profile["peak_hours"]
        avoid_hours  = persona_profile["avoid_hours"]

        if hour in peak_hours:
            hour_factor = 1.35
        elif hour in active_hours:
            hour_factor = 1.00
        elif hour in avoid_hours:
            hour_factor = 0.12   # Almost no engagement during sleep/avoid
        else:
            hour_factor = 0.70   # Outside active window, not in avoid set

        p_open *= hour_factor

        # ── Step 3: Type-specific fatigue factor ──────────────────────────
        # Use the per-type fatigue value, NOT global fatigue
        # This models the key insight: a user fatigued on promo can still love social
        type_fatigue = fatigue_per_type.get(notif_type, global_fatigue)

        # Exponential decay — at type_fatigue=0: factor=1.0,
        # at 0.5: factor≈0.29, at 1.0: factor≈0.08
        fatigue_factor = math.exp(-2.5 * type_fatigue)
        p_open *= fatigue_factor

        # ── Step 4: Type affinity multiplier ─────────────────────────────
        type_affinity = persona_profile["type_affinity"].get(notif_type, 0.80)
        p_open *= type_affinity

        # ── Step 5: Day-of-week factor ────────────────────────────────────
        is_weekend   = day_of_week in (5, 6)
        specials     = persona_profile.get("specials", {})
        weekend_boost = specials.get("weekend_boost", 0.0)
        day_factor   = (1.0 + weekend_boost) if is_weekend else 1.0
        p_open *= day_factor

        # ── Step 6: Persona-specific special rules ────────────────────────

        # Power user: in-session boost
        if "session_boost" in specials and app_session_active:
            p_open += specials["session_boost"]

        # Casual user: off-window sends are heavily penalized
        if "off_window_penalty" in specials:
            if hour not in active_hours:
                p_open *= specials["off_window_penalty"]

        # Night owl: morning penalty (8AM–11AM = maximum frustration)
        if "morning_penalty_hours" in specials:
            if hour in specials["morning_penalty_hours"]:
                p_open *= specials["morning_penalty_mult"]

        # Deal hunter: promo at peak hours gets big bonus
        if "promo_peak_hours" in specials and notif_type == "promo":
            if hour in specials["promo_peak_hours"]:
                p_open += specials["promo_peak_bonus"]

        # ── Step 7: Spam penalties ────────────────────────────────────────
        if notifs_sent_1h >= BURST_THRESHOLD_1H:
            p_open *= BURST_PENALTY
        if notifs_sent_24h >= SPAM_THRESHOLD_HARD:
            p_open *= SPAM_PENALTY_HARD
        elif notifs_sent_24h >= SPAM_THRESHOLD_SOFT:
            p_open *= SPAM_PENALTY_SOFT

        # ── Step 8: Urgency modifier ──────────────────────────────────────
        p_open *= URGENCY_FACTOR.get(urgency, 1.0)

        # ── Step 9: Content freshness penalty ────────────────────────────
        if content_freshness < 0.5:
            p_open *= 0.70

        # ── Step 10: Scheduling delay bonus ──────────────────────────────
        if is_scheduled:
            p_open *= 1.10   # Slight boost — user chose a better moment

        # Clamp to valid probability range
        p_open = max(0.02, min(0.95, p_open))

        # ── Opt-out check ─────────────────────────────────────────────────
        opt_out_threshold = persona_profile["opt_out_threshold"]

        # Risk-based opt-out: stochastic check
        if opt_out_risk_score > opt_out_threshold:
            # At risk just above threshold: 50% chance of opt-out
            # At extreme risk (1.0): near-certain opt-out
            excess = (opt_out_risk_score - opt_out_threshold) / (1.0 - opt_out_threshold + 1e-6)
            opt_out_prob = 0.50 + 0.45 * excess
            if random.random() < opt_out_prob:
                return "opted_out"

        # Hard fatigue threshold: if global fatigue is catastrophically high
        if global_fatigue > 0.90 and random.random() < 0.60:
            return "opted_out"

        # Consecutive ignore threshold (persona-specific burnout check)
        ignore_threshold = persona_profile.get("fatigue_ignore_threshold", 10)
        if consecutive_ignores >= ignore_threshold and random.random() < 0.35:
            return "opted_out"

        # ── Outcome roll ──────────────────────────────────────────────────
        roll = random.random()

        # Conditional click probability given open
        # Higher engagement users click more
        base_eng = persona_profile["base_engagement"]
        p_click_given_open = max(0.20, min(0.80,
            0.50 + (base_eng - 0.50) * 0.30
        ))

        p_opened_and_clicked = p_open * p_click_given_open
        p_opened             = p_open
        p_dismissed          = p_open + 0.12   # Small band above open

        if roll < p_opened_and_clicked:
            return "opened_and_clicked"
        elif roll < p_opened:
            return "opened"
        elif roll < p_dismissed:
            return "dismissed"
        else:
            return "ignored"

    def compute_reward(
        self,
        *,
        outcome:        str,
        decision:       str,
        notif_type:     str,
        hour:           int,
        global_fatigue: float,
        notifs_sent_24h: int,
        type_affinity:  float,
        global_fatigue_before: float,
    ) -> dict:
        """
        Multi-objective reward: engagement + retention + revenue.

        Weights: total = 0.6×engagement + 0.3×retention + 0.1×revenue

        This multi-objective design reflects the real Meta tradeoff:
        short-term clicks vs. long-term user retention.
        """
        BAD_HOURS = {0, 1, 2, 3, 4, 5}

        # ── Engagement reward ─────────────────────────────────────────────
        engagement_base = {
            "opened_and_clicked": +1.50,
            "opened":             +1.00,
            "dismissed":          -0.30,
            "ignored":            -0.50,
            "opted_out":          -3.00,
            "skipped":             0.00,
        }.get(outcome, 0.0)

        eng = engagement_base

        if decision == "send":
            if hour in BAD_HOURS:
                eng -= 0.50
            if notifs_sent_24h >= SPAM_THRESHOLD_HARD:
                eng -= 0.30
            elif notifs_sent_24h >= SPAM_THRESHOLD_SOFT:
                eng -= 0.15
            if type_affinity >= 1.30:
                eng += 0.20   # Bonus for sending preferred content
            if global_fatigue_before > 0.70:
                eng -= 0.40   # Penalty for sending to fatigued user

        elif decision == "skip":
            # Smart skip: reward restraint when conditions are bad
            if global_fatigue_before > 0.50 or hour in BAD_HOURS:
                eng = +0.15
            else:
                eng = -0.10   # Missed opportunity penalty

        elif decision == "schedule":
            # Scheduling is a mild positive when fatigue is moderate
            if 0.30 < global_fatigue_before <= 0.60:
                eng += 0.10

        # ── Retention reward ──────────────────────────────────────────────
        retention_map = {
            "opened_and_clicked": +0.30,
            "opened":             +0.15,
            "dismissed":          -0.15,
            "ignored":            -0.25,
            "opted_out":          -2.00,
            "skipped":             0.00,
        }
        ret = retention_map.get(outcome, 0.0)

        # Smart skipping when fatigued is good for retention
        if outcome == "skipped" and global_fatigue_before > 0.50:
            ret = +0.20

        # ── Revenue proxy reward ──────────────────────────────────────────
        rev = 0.0
        if decision in ("send", "schedule") and notif_type == "promo":
            if outcome == "opened_and_clicked":
                rev = +0.80
            elif outcome == "opened":
                rev = +0.30

        # ── Weighted total ────────────────────────────────────────────────
        total = 0.6 * eng + 0.3 * ret + 0.1 * rev

        return {
            "total":       round(total, 4),
            "engagement":  round(eng, 4),
            "retention":   round(ret, 4),
            "revenue":     round(rev, 4),
        }

    @staticmethod
    def outcome_label(outcome: str) -> str:
        labels = {
            "opened_and_clicked": "Opened and clicked through ✓",
            "opened":             "Opened (no click)",
            "dismissed":          "Swiped away",
            "ignored":            "Left unread in tray",
            "opted_out":          "⚠️  OPTED OUT — notifications disabled",
            "skipped":            "Agent chose not to send",
        }
        return labels.get(outcome, outcome)

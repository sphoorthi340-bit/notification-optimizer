"""
fatigue_engine.py — Per-content-type fatigue modeling for Notification Optimizer.
Owner: Member B

KEY DESIGN PRINCIPLE: Fatigue is NOT global — it accumulates and recovers
independently per content type. This is the main differentiator from naive
notification systems that only track total notification count.

Architecture:
  - 4 per-type fatigue scores (social, promo, system, reco) ∈ [0.0, 1.0]
  - 1 global_fatigue = weighted average of per-type scores
  - Opt-out risk computed from global_fatigue × mismatch signals
  - Temporal decay: fatigue drops naturally when agent skips or time passes
"""

from __future__ import annotations
import math
from typing import Dict, Tuple


# Type weights in global_fatigue calculation.
# Promo contributes more to burnout because it's the most resented type.
FATIGUE_WEIGHTS: Dict[str, float] = {
    "social": 0.20,
    "promo":  0.40,   # Promo burnout counts double
    "system": 0.15,
    "reco":   0.25,
}

CONTENT_TYPES = ["social", "promo", "system", "reco"]

# Base fatigue increment per outcome, BEFORE persona multiplier
BASE_FATIGUE_DELTA: Dict[str, float] = {
    "opened_and_clicked": -1.0,   # Multiplied by recovery_rate → negative delta
    "opened":             -0.5,
    "dismissed":          +1.2,
    "ignored":            +1.5,
    "opted_out":          +3.0,   # Irrelevant — episode ends, but recorded
    "skipped":             0.0,
}

# Natural per-step recovery (even with no sends, fatigue drifts down)
NATURAL_DECAY_PER_STEP = 0.015


class FatigueEngine:
    """
    Tracks and updates per-type fatigue state for a single episode.

    State:
        _fatigue_per_type: Dict[str, float]  — the 4 per-type fatigue values
    """

    def __init__(self):
        self._fatigue: Dict[str, float] = {t: 0.0 for t in CONTENT_TYPES}
        self._consecutive_ignores: int = 0
        self._persona_profile: dict = {}

    def reset(
        self,
        persona_profile: dict,
        initial_global_fatigue: float = 0.0,
    ) -> None:
        """
        Start fresh for a new episode.

        Args:
            persona_profile: Profile dict from PersonaEngine (has fatigue_rate, recovery_rate)
            initial_global_fatigue: Pre-seeded fatigue level (used in hard task: 0.45)
        """
        self._persona_profile = persona_profile
        self._consecutive_ignores = 0

        # Distribute initial fatigue across types weighted by persona's type sensitivity
        # Types the persona hates (high fatigue_rate) start with more initial fatigue
        if initial_global_fatigue > 0.0:
            rates = persona_profile.get("fatigue_rate", {t: 0.08 for t in CONTENT_TYPES})
            total_rate = sum(rates.values())
            for t in CONTENT_TYPES:
                weight = rates.get(t, 0.08) / total_rate
                # Distribute with persona-specific weighting + small noise
                self._fatigue[t] = min(1.0, initial_global_fatigue * weight * 4.0)
        else:
            self._fatigue = {t: 0.0 for t in CONTENT_TYPES}

    def update(
        self,
        action_decision: str,
        notif_type: str,
        outcome: str,
    ) -> Tuple[Dict[str, float], float, int]:
        """
        Update fatigue state based on the latest action and outcome.

        Returns:
            (per_type_fatigue, global_fatigue, consecutive_ignores)
        """
        profile = self._persona_profile

        if action_decision == "skip":
            # Natural recovery when agent skips
            for t in CONTENT_TYPES:
                self._fatigue[t] = max(
                    0.0,
                    self._fatigue[t] - NATURAL_DECAY_PER_STEP
                )
            # Ignores streak resets if agent chose to skip (user wasn't tested)
            # Keep it as-is — user hasn't been pushed
            return self.get_state()

        if action_decision == "schedule":
            # Scheduling is treated like a deferred send — minimal fatigue delta
            for t in CONTENT_TYPES:
                self._fatigue[t] = max(
                    0.0,
                    self._fatigue[t] - NATURAL_DECAY_PER_STEP * 0.5
                )
            return self.get_state()

        # ── SEND: compute fatigue delta for the notified type ─────────────
        base_delta = BASE_FATIGUE_DELTA.get(outcome, 0.0)
        rates = profile.get("fatigue_rate",   {t: 0.08 for t in CONTENT_TYPES})
        recovs = profile.get("recovery_rate", {t: 0.04 for t in CONTENT_TYPES})

        if base_delta < 0:
            # Positive outcome → recovery, scaled by per-type recovery rate
            type_delta = base_delta * recovs.get(notif_type, 0.04)
        else:
            # Negative outcome → fatigue accumulation, scaled by per-type rate
            type_delta = base_delta * rates.get(notif_type, 0.08)

        self._fatigue[notif_type] = max(
            0.0,
            min(1.0, self._fatigue[notif_type] + type_delta)
        )

        # Natural recovery on all OTHER types (time passes)
        for t in CONTENT_TYPES:
            if t != notif_type:
                self._fatigue[t] = max(
                    0.0,
                    self._fatigue[t] - NATURAL_DECAY_PER_STEP
                )

        # ── Consecutive ignores tracker ───────────────────────────────────
        if outcome == "ignored":
            self._consecutive_ignores += 1
        elif outcome in ("opened", "opened_and_clicked"):
            self._consecutive_ignores = 0
        elif outcome == "dismissed":
            self._consecutive_ignores += 1  # dismissed still counts as non-engagement
        # skipped: don't change streak

        # ── Social butterfly special: spike on 3+ consecutive ignores ─────
        specials = profile.get("specials", {})
        cit = specials.get("consecutive_ignore_threshold", 999)
        spike = specials.get("consecutive_ignore_spike", 0.0)
        if self._consecutive_ignores >= cit and spike > 0:
            # Apply spike to ALL types (user is broadly fed up)
            for t in CONTENT_TYPES:
                self._fatigue[t] = min(1.0, self._fatigue[t] + spike * 0.25)

        return self.get_state()

    def get_state(self) -> Tuple[Dict[str, float], float, int]:
        """
        Return current fatigue state.

        Returns:
            (per_type_dict, global_fatigue, consecutive_ignores)
        """
        per_type = {t: round(self._fatigue[t], 4) for t in CONTENT_TYPES}
        global_f = self._compute_global_fatigue()
        return per_type, round(global_f, 4), self._consecutive_ignores

    def compute_opt_out_risk(
        self,
        p_open: float,
        hour: int,
        notif_type: str,
    ) -> float:
        """
        Compute opt-out risk score ∈ [0.0, 1.0].

        Higher risk when:
          - Global fatigue is high
          - The specific type has high fatigue
          - p_open (engagement probability) is low (content doesn't match user)
          - It's a bad hour

        This score is stored in the observation for the agent to inspect.
        The actual opt-out decision is made in BehaviorEngine.simulate_outcome().
        """
        global_f = self._compute_global_fatigue()
        type_f   = self._fatigue.get(notif_type, global_f)

        # Mismatch signal: user is being pushed content they don't want
        mismatch = 1.0 - min(p_open, 1.0)

        # Bad hour multiplier (sending to a sleeping user is risky)
        bad_hour_set = {0, 1, 2, 3, 4, 5}
        hour_factor = 1.4 if hour in bad_hour_set else 1.0

        # Composite risk
        risk = (
            0.5 * global_f
            + 0.3 * type_f
            + 0.2 * mismatch
        ) * hour_factor

        return round(min(1.0, max(0.0, risk)), 4)

    def _compute_global_fatigue(self) -> float:
        """Weighted average of per-type fatigue scores."""
        total = 0.0
        for t, w in FATIGUE_WEIGHTS.items():
            total += w * self._fatigue.get(t, 0.0)
        return total

    @property
    def consecutive_ignores(self) -> int:
        return self._consecutive_ignores

    @property
    def per_type(self) -> Dict[str, float]:
        return dict(self._fatigue)

    @property
    def global_fatigue(self) -> float:
        return self._compute_global_fatigue()

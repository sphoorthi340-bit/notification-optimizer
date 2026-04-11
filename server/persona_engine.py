"""
persona_engine.py — Five user personas for Notification Optimizer.
Owner: Member B

Each persona has a unique psychological profile that governs:
  - When they engage (active hours)
  - What they respond to (type affinities)
  - How quickly they burn out (per-type fatigue rates)
  - When they opt out (thresholds)
  - Special behavioral triggers

These are the 5 personas from the master architecture spec (Doc 1).
"""

from __future__ import annotations
import random
from typing import Dict, List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# PERSONA PROFILES
# ─────────────────────────────────────────────────────────────────────────────

PERSONAS: Dict[str, dict] = {

    # ─── 1. POWER USER ───────────────────────────────────────────────────────
    "power_user": {
        "display_name":       "Power User",
        "description":        "Instagram addict. Phone always in hand. Checks 100x/day.",

        # Engagement
        "base_engagement":    0.75,
        "opt_out_threshold":  0.90,    # Very tolerant — needs a LOT of spam to opt out

        # Temporal
        # Active 6AM–11PM (very wide window)
        "active_hours":       list(range(6, 23)),           # 6–22 inclusive
        "peak_hours":         [8, 9, 12, 17, 18, 19, 20],
        "avoid_hours":        [0, 1, 2, 3, 4, 5],

        # Content affinities  (multiplier applied to open probability)
        "type_affinity": {
            "social": 1.40,   # Loves social content
            "reco":   1.30,   # Also loves recommendations
            "system": 0.90,
            "promo":  0.70,   # Tolerates promo, but doesn't love it
        },

        # Per-type fatigue speed (how fast each type accumulates fatigue per ignored notif)
        "fatigue_rate": {
            "social": 0.03,   # Slow — social is its thing
            "reco":   0.04,
            "system": 0.05,
            "promo":  0.07,   # Promo builds fatigue a bit faster
        },

        # Recovery rates (fatigue reduction per positive outcome per type)
        "recovery_rate": {
            "social": 0.06,
            "reco":   0.05,
            "system": 0.04,
            "promo":  0.03,
        },

        # Needs 15+ ignores before meaningful fatigue builds
        "fatigue_ignore_threshold": 15,

        # Special behaviors (flags checked by BehaviorEngine)
        "specials": {
            "session_boost":       0.30,   # +0.30 engagement if app_session_active=True
            "weekend_boost":       0.05,   # Slightly more active on weekends
        },
    },

    # ─── 2. CASUAL ───────────────────────────────────────────────────────────
    "casual": {
        "display_name":       "Casual User",
        "description":        "Uses Instagram twice a day — lunch and after dinner. Easily annoyed.",

        "base_engagement":    0.45,
        "opt_out_threshold":  0.55,    # Moderate — gets annoyed faster

        # Only active during lunch and after dinner
        "active_hours":       list(range(12, 15)) + list(range(19, 23)),  # 12-14, 19-22
        "peak_hours":         [12, 13, 20, 21],
        "avoid_hours":        list(range(0, 9)),   # 0–8 (sleep + morning)

        "type_affinity": {
            "social": 1.20,   # Loves social
            "reco":   1.00,
            "system": 0.70,
            "promo":  0.30,   # Really dislikes promo — fast fatigue driver
        },

        "fatigue_rate": {
            "social": 0.05,
            "reco":   0.06,
            "system": 0.08,
            "promo":  0.15,   # Promo fatigues extremely fast
        },

        "recovery_rate": {
            "social": 0.04,
            "reco":   0.03,
            "system": 0.03,
            "promo":  0.01,
        },

        "fatigue_ignore_threshold": 5,   # 5–6 ignores → fatigued

        "specials": {
            # Sends outside active window get 0.10× engagement (Doc 1 spec)
            "off_window_penalty":     0.10,
        },
    },

    # ─── 3. NIGHT OWL ────────────────────────────────────────────────────────
    "night_owl": {
        "display_name":       "Night Owl",
        "description":        "Gamer/creator. Awake 10PM–4AM, sleeps till noon.",

        "base_engagement":    0.60,
        "opt_out_threshold":  0.65,

        # Active hours cross midnight: 22–04
        "active_hours":       list(range(22, 24)) + list(range(0, 5)),
        "peak_hours":         [22, 23, 0, 1, 2],
        "avoid_hours":        list(range(8, 18)),   # 8AM–5PM (asleep / groggy)

        "type_affinity": {
            "reco":   1.50,   # Loves recommendations (shows/games to binge)
            "system": 1.20,
            "social": 1.00,
            "promo":  0.70,
        },

        "fatigue_rate": {
            "social": 0.07,
            "reco":   0.04,   # Slow fatigue for reco (it's their jam)
            "system": 0.05,
            "promo":  0.09,
        },

        "recovery_rate": {
            "social": 0.03,
            "reco":   0.07,
            "system": 0.05,
            "promo":  0.02,
        },

        "fatigue_ignore_threshold": 8,   # medium-fast

        "specials": {
            # Any notif between 8AM–11AM gets 0.05× engagement (maximum frustration)
            "morning_penalty_hours": list(range(8, 12)),
            "morning_penalty_mult":  0.05,
        },
    },

    # ─── 4. DEAL HUNTER ──────────────────────────────────────────────────────
    "deal_hunter": {
        "display_name":       "Deal Hunter",
        "description":        "Only cares about sales and discounts. Social notifs are noise.",

        "base_engagement":    0.30,    # Low base — very selective
        "opt_out_threshold":  0.45,    # Low tolerance for irrelevant notifs

        # Deal-check windows: morning check + evening check
        "active_hours":       list(range(9, 12)) + list(range(18, 21)),  # 9-11, 18-20
        "peak_hours":         [9, 18],   # Deal check windows
        "avoid_hours":        list(range(0, 7)) + list(range(22, 24)),

        "type_affinity": {
            "promo":  2.00,   # 2× engagement multiplier — loves deals
            "reco":   0.60,
            "system": 0.50,
            "social": 0.05,   # Might as well not send — guaranteed ignore
        },

        "fatigue_rate": {
            "social": 0.20,   # Very fast for non-promo (2 ignores → fatigued for type)
            "reco":   0.15,
            "system": 0.12,
            "promo":  0.03,   # Slow for promo — loves it
        },

        "recovery_rate": {
            "social": 0.01,
            "reco":   0.02,
            "system": 0.02,
            "promo":  0.08,
        },

        "fatigue_ignore_threshold": 2,   # Very fast — 2 ignores → fatigued

        "specials": {
            # Promo at 9AM or 6PM gets +0.4 engagement bonus (Doc 1 spec)
            "promo_peak_hours":   [9, 18],
            "promo_peak_bonus":   0.40,
        },
    },

    # ─── 5. SOCIAL BUTTERFLY ─────────────────────────────────────────────────
    "social_butterfly": {
        "display_name":       "Social Butterfly",
        "description":        "Emotionally connected to social network. Deeply values relationships.",

        "base_engagement":    0.55,
        "opt_out_threshold":  0.40,    # LOWEST — most sensitive of all personas

        "active_hours":       list(range(10, 23)),   # 10AM–10PM
        "peak_hours":         [10, 11, 14, 17, 20, 21],
        "avoid_hours":        list(range(0, 7)),

        "type_affinity": {
            "social": 1.80,   # Deep love for social content
            "reco":   1.30,
            "system": 0.70,
            "promo":  0.02,   # Almost guaranteed ignore → fast fatigue spike
        },

        "fatigue_rate": {
            "social": 0.02,   # Very slow — social rarely fatigues them
            "reco":   0.05,
            "system": 0.07,
            "promo":  0.25,   # Promo = instant fatigue bomb
        },

        "recovery_rate": {
            "social": 0.10,   # Recovers fast from social engagement
            "reco":   0.05,
            "system": 0.03,
            "promo":  0.01,
        },

        "fatigue_ignore_threshold": 3,   # Very fast — 3 consecutive ignores → +0.3 spike

        "specials": {
            # 3 consecutive ignored notifs → instant +0.3 fatigue spike (Doc 1 spec)
            "consecutive_ignore_threshold": 3,
            "consecutive_ignore_spike":     0.30,
            "weekend_boost": 0.10,
        },
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# PERSONA ENGINE CLASS
# ─────────────────────────────────────────────────────────────────────────────

class PersonaEngine:
    """
    Manages persona selection, validation, and profile access.
    Used by UserSimulator to initialize per-episode user state.
    """

    def __init__(self):
        self.current_persona: str = "power_user"
        self.profile: dict = PERSONAS["power_user"]

    def set_persona(self, persona_type: str) -> dict:
        """
        Set active persona. Returns the profile dict.
        Validates persona name — falls back to power_user on unknown.
        """
        if persona_type not in PERSONAS:
            print(f"[PersonaEngine] Unknown persona '{persona_type}', defaulting to power_user")
            persona_type = "power_user"
        self.current_persona = persona_type
        self.profile = PERSONAS[persona_type]
        return self.profile

    def get_profile(self, persona_type: str | None = None) -> dict:
        """Return profile for given persona (or current if None)."""
        if persona_type is None:
            return self.profile
        return PERSONAS.get(persona_type, PERSONAS["power_user"])

    def compute_activity_level(
        self,
        hour: int,
        global_fatigue: float,
        consecutive_ignores: int,
    ) -> str:
        """
        Map current hour + fatigue state → activity level.
        Returns: 'active' | 'passive' | 'away' | 'asleep'
        """
        p = self.profile

        if hour in p["avoid_hours"]:
            return "asleep"

        if hour in p["active_hours"]:
            base = "active" if hour in p["peak_hours"] else "passive"
        else:
            base = "away"

        # Fatigue degrades activity
        if global_fatigue > 0.80 and base == "active":
            return "passive"
        if global_fatigue > 0.65 and base == "passive":
            return "away"

        # High consecutive ignores signal user is checked out
        if consecutive_ignores >= 5 and base in ("active", "passive"):
            return "passive"

        return base

    def compute_app_session_active(self, hour: int, activity_level: str) -> bool:
        """
        Probabilistically determine if user has app open.
        In-session engagement gets a large bonus (especially for power_user).
        """
        if activity_level == "asleep":
            return False
        if activity_level == "away":
            return random.random() < 0.05

        # Peak hours → higher session probability
        p = self.profile
        if hour in p["peak_hours"]:
            session_prob = p["base_engagement"] * 0.7
        elif hour in p["active_hours"]:
            session_prob = p["base_engagement"] * 0.4
        else:
            session_prob = 0.1

        return random.random() < session_prob

    def compute_activity_phase(self, hour: int) -> str:
        """Map numeric hour → human activity phase."""
        if 5  <= hour < 12: return "morning"
        if 12 <= hour < 17: return "afternoon"
        if 17 <= hour < 21: return "evening"
        return "night"

    def get_type_affinity(self, notif_type: str) -> float:
        """Return engagement multiplier for a given notification type."""
        return self.profile["type_affinity"].get(notif_type, 0.80)

    def get_fatigue_rate(self, notif_type: str) -> float:
        """Return per-type fatigue accumulation rate per ignored notification."""
        return self.profile["fatigue_rate"].get(notif_type, 0.08)

    def get_recovery_rate(self, notif_type: str) -> float:
        """Return per-type fatigue recovery rate per positive engagement."""
        return self.profile["recovery_rate"].get(notif_type, 0.04)

    def list_personas(self) -> List[str]:
        return list(PERSONAS.keys())

    @staticmethod
    def all_profiles() -> Dict[str, dict]:
        return PERSONAS

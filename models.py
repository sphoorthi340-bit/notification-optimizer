"""
<<<<<<< HEAD
models.py — Core data models for Notification Optimizer.
Owner: Member A (interface contract — DO NOT MODIFY without team sync)

All Pydantic models used across the system.
These are the contracts between Environment, Simulator, Agent, and Grader.
"""

from __future__ import annotations
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, validator


# ─────────────────────────────────────────────────────────────────────────────
# ACTION MODEL  (4-dimensional: 3×4×4×5 = 240 valid combos)
# ─────────────────────────────────────────────────────────────────────────────

VALID_DECISIONS       = ["send", "skip", "schedule"]
VALID_NOTIF_TYPES     = ["social", "promo", "system", "reco"]
VALID_URGENCIES       = ["silent", "low", "medium", "high"]
VALID_DELAY_MINS      = [0, 15, 30, 60, 120]

class NotificationAction(BaseModel):
    """
    The agent's output at each step.

    decision            : Whether to send now, skip entirely, or schedule for later.
    notification_type   : Category of notification content.
    urgency             : Alert level (affects how visibly/loudly the notif appears).
    schedule_delay_mins : When decision='schedule', how many minutes to defer.
                          Ignored when decision='send' or 'skip'.
    """
    decision:             Literal["send", "skip", "schedule"] = "skip"
    notification_type:    Literal["social", "promo", "system", "reco"] = "social"
    urgency:              Literal["silent", "low", "medium", "high"] = "low"
    schedule_delay_mins:  Literal[0, 15, 30, 60, 120] = 0

    @validator("schedule_delay_mins", pre=True)
    def coerce_delay(cls, v):
        """Snap to nearest valid delay bucket."""
        valid = [0, 15, 30, 60, 120]
        if v in valid:
            return v
        # Find nearest valid bucket
        return min(valid, key=lambda x: abs(x - int(v)))

    class Config:
        use_enum_values = True


# ─────────────────────────────────────────────────────────────────────────────
# OBSERVATION MODEL  (22 agent-visible dims + 3 meta + done flag)
# ─────────────────────────────────────────────────────────────────────────────

class NotificationObservation(BaseModel):
    """
    Full environment state returned by reset() and step().

    Grouped into 7 logical sections matching the architecture spec.
    The agent should use all 22 non-meta fields to make decisions.
    """

    # ── TEMPORAL CONTEXT (5) ──────────────────────────────────────────────
    hour_of_day:                  int   = Field(0,   ge=0,   le=23)
    day_of_week:                  int   = Field(0,   ge=0,   le=6)   # 0=Mon…6=Sun
    is_weekend:                   bool  = False
    minutes_since_last_activity:  int   = Field(60,  ge=0)
    activity_phase:               str   = "morning"  # morning|afternoon|evening|night

    # ── USER IDENTITY (2) ─────────────────────────────────────────────────
    user_id:                      int   = Field(0,   ge=0,   le=99)
    persona_type:                 str   = "power_user"
    # power_user | casual | night_owl | deal_hunter | social_butterfly

    # ── BEHAVIORAL STATE (4) ──────────────────────────────────────────────
    activity_level:               str   = "active"   # active|passive|away|asleep
    app_session_active:           bool  = False
    last_open_hours_ago:          float = Field(2.0, ge=0.0)
    consecutive_ignores:          int   = Field(0,   ge=0)

    # ── NOTIFICATION HISTORY (3) ──────────────────────────────────────────
    notifs_sent_1h:               int   = Field(0,   ge=0)
    notifs_sent_24h:              int   = Field(0,   ge=0)
    open_rate_7d:                 float = Field(0.5, ge=0.0, le=1.0)

    # ── PER-TYPE FATIGUE (5) — THE KEY DIFFERENTIATOR ────────────────────
    fatigue_social:               float = Field(0.0, ge=0.0, le=1.0)
    fatigue_promo:                float = Field(0.0, ge=0.0, le=1.0)
    fatigue_system:               float = Field(0.0, ge=0.0, le=1.0)
    fatigue_reco:                 float = Field(0.0, ge=0.0, le=1.0)
    global_fatigue:               float = Field(0.0, ge=0.0, le=1.0)

    # ── CONTENT QUEUE (2) ─────────────────────────────────────────────────
    content_freshness_score:      float = Field(0.8, ge=0.0, le=1.0)
    pending_content_types:        List[str] = Field(default_factory=list)

    # ── RISK SIGNAL (1) ───────────────────────────────────────────────────
    opt_out_risk_score:           float = Field(0.0, ge=0.0, le=1.0)

    # ── META — not used by agent, used by grader (3) ─────────────────────
    step_count:                   int   = 0
    last_reward:                  float = 0.0
    episode_cumulative_reward:    float = 0.0

    # ── DONE FLAG ─────────────────────────────────────────────────────────
    done:                         bool  = False

    class Config:
        # Allow extra fields for forward compatibility
        extra = "allow"


# ─────────────────────────────────────────────────────────────────────────────
# STEP HISTORY RECORD  (what gets stored in episode_history for the grader)
# ─────────────────────────────────────────────────────────────────────────────

class StepRecord(BaseModel):
    """One row in episode_history. Grader reads these."""
    step:               int
    action:             dict              # NotificationAction.dict()
    outcome:            str
    reward:             float
    fatigue_before:     float             # global_fatigue BEFORE the action
    fatigue_social_before:   float = 0.0
    fatigue_promo_before:    float = 0.0
    fatigue_system_before:   float = 0.0
    fatigue_reco_before:     float = 0.0
    hour_of_day:        int
    persona_type:       str
    consecutive_ignores_before: int = 0
    opt_out_risk_before: float = 0.0

    class Config:
        extra = "allow"


# ─────────────────────────────────────────────────────────────────────────────
# EPISODE RESULT  (what grade() returns)
# ─────────────────────────────────────────────────────────────────────────────

class EpisodeResult(BaseModel):
    score:       float = Field(ge=0.0, le=1.0)
    breakdown:   dict  = Field(default_factory=dict)
    task:        str   = "easy"
=======
models.py — Defines the Action and Observation types for the Notification Optimizer.

The Action is what the AI agent DOES each step.
The Observation is what the AI agent SEES each step.

These MUST use Pydantic and inherit from OpenEnv's base types.
"""

from typing import List, Optional
from pydantic import Field

class Action:
    pass

class Observation:
    pass     


class NotificationAction(Action):
    """
    The 4-dimensional action the agent takes each step.

    Even when decision="skip", include the other fields with default values.
    The environment will ignore them for skip actions.
    """

    decision: str = Field(
        default="skip",
        description="Main decision: 'send' to send a notification, 'skip' to send nothing, 'schedule' to delay sending"
    )

    notification_type: str = Field(
        default="social",
        description="Type of notification: 'social' (friend activity), 'promo' (deals/ads), 'system' (app updates), 'reco' (content recommendations)"
    )

    urgency: str = Field(
        default="medium",
        description="How urgently to present: 'silent' (no sound/vibration), 'low' (subtle), 'medium' (normal), 'high' (prominent)"
    )

    schedule_delay_mins: int = Field(
        default=0,
        description="Minutes to delay sending: 0 (immediate), 15, 30, 60, or 120"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "decision": "send",
                "notification_type": "social",
                "urgency": "medium",
                "schedule_delay_mins": 0
            }
        }


class NotificationObservation(Observation):
    """
    The 22-field state the agent observes each step.
    """

    # ── TEMPORAL CONTEXT ──────────────────────────────────────────
    hour_of_day: int = Field(default=12, description="Current simulated hour (0=midnight, 12=noon, 23=11PM)")
    day_of_week: int = Field(default=0, description="Day of week: 0=Monday ... 6=Sunday")
    is_weekend: bool = Field(default=False, description="True if Saturday or Sunday")
    minutes_since_last_activity: int = Field(default=60, description="Minutes since user last opened the app")
    activity_phase: str = Field(default="afternoon", description="Time of day phase: 'morning' (6-11), 'afternoon' (12-17), 'evening' (18-21), 'night' (22-5)")

    # ── USER IDENTITY ──────────────────────────────────────────────
    user_id: int = Field(default=0, description="Simulated user ID (0-99)")
    persona_type: str = Field(default="casual", description="User behavioral persona: 'power_user', 'casual', 'night_owl', 'deal_hunter', 'social_butterfly'")

    # ── BEHAVIORAL STATE ───────────────────────────────────────────
    activity_level: str = Field(default="passive", description="Current user activity: 'active', 'passive', 'away', 'asleep'")
    app_session_active: bool = Field(default=False, description="True if user is currently in an active app session")
    last_open_hours_ago: float = Field(default=2.0, description="Hours since user last opened any notification")
    consecutive_ignores: int = Field(default=0, description="Number of notifications ignored in a row (0-20)")

    # ── NOTIFICATION HISTORY ───────────────────────────────────────
    notifs_sent_1h: int = Field(default=0, description="Notifications sent in the last simulated hour")
    notifs_sent_24h: int = Field(default=0, description="Notifications sent in the last 24 simulated hours")
    open_rate_7d: float = Field(default=0.5, description="Rolling 7-day notification open rate (0.0 to 1.0)")

    # ── PER-TYPE FATIGUE ──────────────────────────────────────────
    fatigue_social: float = Field(default=0.0, description="Fatigue from social notifications (0.0=fresh, 1.0=burned out)")
    fatigue_promo: float = Field(default=0.0, description="Fatigue from promo notifications")
    fatigue_system: float = Field(default=0.0, description="Fatigue from system notifications")
    fatigue_reco: float = Field(default=0.0, description="Fatigue from recommendation notifications")
    global_fatigue: float = Field(default=0.0, description="Weighted average fatigue across all types (0.0=none, 1.0=critical)")

    # ── CONTENT QUEUE ──────────────────────────────────────────────
    content_freshness_score: float = Field(default=1.0, description="How fresh the pending content is (1.0=very fresh, 0.0=stale)")
    pending_content_types: List[str] = Field(
        default_factory=lambda: ["social", "promo", "system", "reco"],
        description="List of notification types that have content ready to send"
    )

    # ── RISK SIGNALS ───────────────────────────────────────────────
    opt_out_risk_score: float = Field(default=0.0, description="Risk of user opting out (0.0=safe, 1.0=very likely)")

    # ── META ──────────────────────────────────────────────────────
    step_count: int = Field(default=0, description="Current step number in this episode")
    last_reward: float = Field(default=0.0, description="Reward received in the previous step")
    episode_cumulative_reward: float = Field(default=0.0, description="Total reward accumulated this episode")
    done: bool = Field(default=False, description="True if the episode has ended")

    class Config:
        json_schema_extra = {
            "example": {
                "hour_of_day": 14,
                "day_of_week": 2,
                "is_weekend": False,
                "minutes_since_last_activity": 30,
                "activity_phase": "afternoon",
                "user_id": 42,
                "persona_type": "casual",
                "activity_level": "passive",
                "app_session_active": False,
                "last_open_hours_ago": 1.5,
                "consecutive_ignores": 0,
                "notifs_sent_1h": 1,
                "notifs_sent_24h": 3,
                "open_rate_7d": 0.6,
                "fatigue_social": 0.1,
                "fatigue_promo": 0.0,
                "fatigue_system": 0.0,
                "fatigue_reco": 0.05,
                "global_fatigue": 0.08,
                "content_freshness_score": 0.9,
                "pending_content_types": ["social", "reco"],
                "opt_out_risk_score": 0.12,
                "step_count": 5,
                "last_reward": 1.0,
                "episode_cumulative_reward": 3.2,
                "done": False
            }
        }
>>>>>>> fb37093bf10721d6e61c7000a845ea59ef31da67

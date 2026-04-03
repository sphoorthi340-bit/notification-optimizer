"""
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

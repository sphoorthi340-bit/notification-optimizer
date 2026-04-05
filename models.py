"""
models.py - Defines the Action and Observation types for the Notification Optimizer.
Owner: Teammate A (interface contract - DO NOT MODIFY without team sync)
"""

from __future__ import annotations
from typing import List
from pydantic import Field
from openenv.core.env_server.types import Action, Observation


class NotificationAction(Action):
    decision: str = Field(default="skip", description="'send' | 'skip' | 'schedule'")
    notification_type: str = Field(default="social", description="'social' | 'promo' | 'system' | 'reco'")
    urgency: str = Field(default="low", description="'silent' | 'low' | 'medium' | 'high'")
    schedule_delay_mins: int = Field(default=0, description="0 | 15 | 30 | 60 | 120")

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
    # TEMPORAL (5)
    hour_of_day: int = Field(default=12)
    day_of_week: int = Field(default=0)
    is_weekend: bool = Field(default=False)
    minutes_since_last_activity: int = Field(default=60)
    activity_phase: str = Field(default="afternoon")

    # USER IDENTITY (2)
    user_id: int = Field(default=0)
    persona_type: str = Field(default="casual")

    # BEHAVIORAL STATE (4)
    activity_level: str = Field(default="passive")
    app_session_active: bool = Field(default=False)
    last_open_hours_ago: float = Field(default=2.0)
    consecutive_ignores: int = Field(default=0)

    # NOTIFICATION HISTORY (3)
    notifs_sent_1h: int = Field(default=0)
    notifs_sent_24h: int = Field(default=0)
    open_rate_7d: float = Field(default=0.5)

    # PER-TYPE FATIGUE (5)
    fatigue_social: float = Field(default=0.0)
    fatigue_promo: float = Field(default=0.0)
    fatigue_system: float = Field(default=0.0)
    fatigue_reco: float = Field(default=0.0)
    global_fatigue: float = Field(default=0.0)

    # CONTENT QUEUE (2)
    content_freshness_score: float = Field(default=1.0)
    pending_content_types: List[str] = Field(default_factory=lambda: ["social", "promo", "system", "reco"])

    # RISK SIGNAL (1)
    opt_out_risk_score: float = Field(default=0.0)

    # META (3)
    step_count: int = Field(default=0)
    last_reward: float = Field(default=0.0)
    episode_cumulative_reward: float = Field(default=0.0)
    done: bool = Field(default=False)

    class Config:
        extra = "allow"
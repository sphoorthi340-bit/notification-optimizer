"""
models.py - Action and Observation schemas for Notification Optimizer v2.
"""
from __future__ import annotations
from typing import List, Optional
from pydantic import Field
from openenv.core.env_server.types import Action, Observation


class NotificationAction(Action):
    # Standard action fields
    decision: Optional[str] = Field(default="skip",
        description="'send' | 'skip' | 'schedule'")
    notification_type: Optional[str] = Field(default="social",
        description="'social' | 'promo' | 'system' | 'reco'")
    urgency: Optional[str] = Field(default="low",
        description="'silent' | 'low' | 'medium' | 'high'")
    schedule_delay_mins: Optional[int] = Field(default=0,
        description="0 | 15 | 30 | 60 | 120")

    # Firefighter triage fields
    send_now_id: Optional[str] = Field(default=None,
        description="Queue item ID to send immediately")
    schedule_id: Optional[str] = Field(default=None,
        description="Queue item ID to schedule")
    discard_ids: Optional[List[str]] = Field(default=None,
        description="Queue item IDs to discard")

    class Config:
        extra = "allow"


class NotificationObservation(Observation):
    # Universal fields
    situation_description: str = Field(default="")
    available_types: List[str] = Field(
        default_factory=lambda: ["social", "promo", "system", "reco"])
    current_hour: int = Field(default=12)

    # Archivist
    history_summary: Optional[str] = Field(default=None)

    # Scheduler
    sends_remaining: Optional[int] = Field(default=None)
    current_day: Optional[int] = Field(default=None)
    upcoming_windows: Optional[str] = Field(default=None)
    window_quality: Optional[str] = Field(default=None)

    # Negotiator
    user_score: Optional[float] = Field(default=None)
    business_score: Optional[float] = Field(default=None)
    tension: Optional[str] = Field(default=None)
    available_action_hint: Optional[str] = Field(default=None)

    # Firefighter
    notification_queue: Optional[List[dict]] = Field(default=None)

    # Sommelier
    user_profile: Optional[str] = Field(default=None)
    current_context: Optional[str] = Field(default=None)

    # Meta — packed by my_environment.py
    step_count: Optional[int] = Field(default=0)
    last_reward: Optional[float] = Field(default=0.0)
    episode_cumulative_reward: Optional[float] = Field(default=0.0)
    done: Optional[bool] = Field(default=False)

    class Config:
        extra = "allow"
"""
server/my_environment.py — The core OpenEnv Environment class.

Stage A: Stub version — returns hardcoded data, just makes the server start.
Stage B: Wire to Teammate B's simulator (Day 3-4)
Stage C: Wire to Teammate B's grader (Day 6-7)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openenv.core.env_server.interfaces import Environment
from models import NotificationAction, NotificationObservation


class NotificationEnvironment(Environment):
    """
    The main environment class. Inherits from OpenEnv's Environment interface.
    """

    def __init__(self):
        self.current_task = "easy"
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.episode_history = []
        self.current_obs = None
        self.is_done = False

    def reset(self, task: str = "easy") -> NotificationObservation:
        self.current_task = task
        self.step_count = 0
        self.cumulative_reward = 0.0
        self.episode_history = []
        self.is_done = False

        self.current_obs = NotificationObservation(
            hour_of_day=9,
            day_of_week=1,
            is_weekend=False,
            minutes_since_last_activity=15,
            activity_phase="morning",
            user_id=1,
            persona_type="power_user",
            activity_level="active",
            app_session_active=True,
            last_open_hours_ago=0.5,
            consecutive_ignores=0,
            notifs_sent_1h=0,
            notifs_sent_24h=0,
            open_rate_7d=0.7,
            fatigue_social=0.0,
            fatigue_promo=0.0,
            fatigue_system=0.0,
            fatigue_reco=0.0,
            global_fatigue=0.0,
            content_freshness_score=1.0,
            pending_content_types=["social", "promo", "system", "reco"],
            opt_out_risk_score=0.0,
            step_count=0,
            last_reward=0.0,
            episode_cumulative_reward=0.0,
            done=False
        )
        return self.current_obs

    def step(self, action: NotificationAction) -> NotificationObservation:
        if self.is_done:
            self.current_obs.done = True
            return self.current_obs

        # Stage A: simple stub reward
        reward = 1.0 if action.decision == "send" else 0.1
        self.cumulative_reward += reward
        self.step_count += 1

        self.episode_history.append({
            "step": self.step_count,
            "action": action.dict(),
            "outcome": "opened",
            "reward": reward,
            "state_before": self.current_obs.dict()
        })

        max_steps = {"easy": 15, "medium": 15, "hard": 30}.get(self.current_task, 15)
        if self.step_count >= max_steps:
            self.is_done = True

        self.current_obs.step_count = self.step_count
        self.current_obs.last_reward = reward
        self.current_obs.episode_cumulative_reward = self.cumulative_reward
        self.current_obs.done = self.is_done

        return self.current_obs

    def state(self) -> NotificationObservation:
        if self.current_obs is None:
            return self.reset()
        return self.current_obs

    def grade(self) -> dict:
        max_possible = {"easy": 15 * 1.5, "medium": 15 * 1.5, "hard": 30 * 1.5}.get(self.current_task, 22.5)
        score = self.cumulative_reward / max_possible
        score = max(0.0, min(1.0, score))
        return {
            "task_id": self.current_task,
            "score": round(score, 4),
            "cumulative_reward": round(self.cumulative_reward, 2),
            "steps_taken": self.step_count,
            "details": {"note": "Stage A stub grader"}
        }
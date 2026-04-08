"""
server/my_environment.py - The core OpenEnv Environment class.
Stage B: Wired to Teammate B's simulator.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openenv.core.env_server.interfaces import Environment
from models import NotificationAction, NotificationObservation

from .simulator import UserSimulator
from .grader import grade_episode


TASK_PERSONA_MAP = {
    "easy":        "power_user",
    "medium":      "casual",
    "hard":        "social_butterfly",
    "night_shift": "night_owl",
    "deal_chaser": "deal_hunter",
}

MAX_STEPS = {
    "easy":        15,
    "medium":      15,
    "hard":        30,
    "night_shift": 20,
    "deal_chaser": 20,
}


class NotificationEnvironment(Environment):

    def __init__(self):
        self.simulator = UserSimulator()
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

        persona = TASK_PERSONA_MAP.get(task, "power_user")
        self.simulator.reset(persona_type=persona, task=task)

        obs_dict = self.simulator.get_observation()
        self.current_obs = NotificationObservation(**obs_dict)
        return self.current_obs

    def step(self, action: NotificationAction) -> tuple[NotificationObservation, float, bool, dict]:
        if self.is_done:
            self.current_obs.done = True
            return self.current_obs, 0.0, True, {}

        obs_before = self.simulator.get_observation()

        outcome = self.simulator.simulate_response(action)
        reward_dict = self.simulator.compute_reward(action, outcome)
        reward = reward_dict["total"]
        self.cumulative_reward += reward

        opted_out = self.simulator.update_state(action, outcome)
        self.simulator.set_last_reward(reward)

        self.step_count += 1
        self.episode_history.append({
            "step":                       self.step_count,
            "action":                     action.model_dump() if hasattr(action, 'model_dump') else action.dict(),
            "outcome":                    outcome,
            "reward":                     reward,
            "fatigue_before":             obs_before.get("global_fatigue", 0.0),
            "fatigue_social_before":      obs_before.get("fatigue_social", 0.0),
            "fatigue_promo_before":       obs_before.get("fatigue_promo", 0.0),
            "fatigue_system_before":      obs_before.get("fatigue_system", 0.0),
            "fatigue_reco_before":        obs_before.get("fatigue_reco", 0.0),
            "hour_of_day":                obs_before.get("hour_of_day", 0),
            "persona_type":               obs_before.get("persona_type", "casual"),
            "consecutive_ignores_before": obs_before.get("consecutive_ignores", 0),
            "opt_out_risk_before":        obs_before.get("opt_out_risk_score", 0.0),
        })

        max_steps = MAX_STEPS.get(self.current_task, 15)
        if opted_out or self.step_count >= max_steps:
            self.is_done = True

        obs_dict = self.simulator.get_observation()
        obs_dict["step_count"] = self.step_count
        obs_dict["last_reward"] = reward
        obs_dict["episode_cumulative_reward"] = self.cumulative_reward
        obs_dict["done"] = self.is_done
        self.current_obs = NotificationObservation(**obs_dict)

        return self.current_obs, reward, self.is_done, {}

    def state(self) -> NotificationObservation:
        if self.current_obs is None:
            return self.reset()
        return self.current_obs

    def grade(self) -> dict:
        return grade_episode(
            history=self.episode_history,
            task=self.current_task,
            cumulative_reward=self.cumulative_reward,
            step_count=self.step_count,
            max_steps=MAX_STEPS.get(self.current_task, 15),
            final_global_fatigue=self.simulator.global_fatigue,
        )
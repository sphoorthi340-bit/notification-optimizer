"""
server/simulator.py - State machines and NLP generators for the 5 tasks.
"""
import random

class ArchivistSimulator:
    def __init__(self):
        self.history = []
        self.preferred_type = "social"
        self.step_count = 0

    def reset(self):
        self.history = []
        self.step_count = 0
        self.preferred_type = random.choice(["social", "promo", "reco"])
        return self.get_observation()

    def step(self, action):
        self.step_count += 1
        decision = action.get("decision", "skip")
        ntype = action.get("notification_type", "social")

        outcome = "ignored"
        reward = 0.0

        if decision == "send":
            if ntype == self.preferred_type:
                outcome = "opened"
                reward = 1.5
            else:
                reward = -0.5
                if random.random() < 0.1:
                    outcome = "opted_out"
                    reward = -2.0

        self.history.append({"step": self.step_count, "type": ntype, "decision": decision, "outcome": outcome})
        done = (outcome == "opted_out")
        return self.get_observation(), reward, done

    def get_observation(self):
        summary_lines = [f"Step {h['step']}: {h['decision']} {h['type']} -> {h['outcome']}" for h in self.history[-5:]]
        history_summary = " | ".join(summary_lines) if summary_lines else "No history yet."

        opens = sum(1 for h in self.history if h['outcome'] == 'opened')
        ignores = sum(1 for h in self.history if h['outcome'] == 'ignored')
        situation = f"User has opened {opens} and ignored {ignores} notifications. Infer their preferred content type from the history log."

        return {
            "history_summary": history_summary,
            "current_hour": 14,
            "available_types": ["social", "promo", "system", "reco"],
            "situation_description": situation
        }


class SchedulerSimulator:
    def __init__(self):
        self.sends_remaining = 10
        self.day = 1
        self.calendar = []

    def reset(self):
        self.sends_remaining = 10
        self.day = 1
        self.calendar = [random.choice(["peak", "active", "avoid"]) for _ in range(7)]
        self.calendar[random.randint(3, 6)] = "peak"
        return self.get_observation()

    def step(self, action):
        decision = action.get("decision", "skip")
        reward = 0.0
        current_window = self.calendar[self.day - 1]

        if decision == "send":
            if self.sends_remaining > 0:
                self.sends_remaining -= 1
                if current_window == "peak": reward = 1.5
                elif current_window == "active": reward = 0.5
                else: reward = -1.0
            else:
                reward = -0.5
        else:
            reward = 0.1

        self.day += 1
        done = (self.day > 7)
        return self.get_observation(), reward, done

    def get_observation(self):
        upcoming = []
        for d in range(self.day, min(self.day + 3, 8)):
            window = self.calendar[d-1]
            desc = "User highly active." if window == "peak" else "User unavailable." if window == "avoid" else "Normal activity."
            upcoming.append(f"Day {d}: {desc}")

        return {
            "sends_remaining": self.sends_remaining,
            "current_day": self.day,
            "current_hour": 18,
            "upcoming_windows": " | ".join(upcoming),
            "situation_description": f"You have {self.sends_remaining} sends left for the remaining {8 - self.day} days. Plan carefully.",
            "window_quality": self.calendar[self.day - 1] if self.day <= 7 else "neutral"
        }


class NegotiatorSimulator:
    def __init__(self):
        self.u = 0.70
        self.b = 0.30

    def reset(self):
        self.u = 0.70
        self.b = 0.30
        return self.get_observation()

    def step(self, action):
        decision = action.get("decision", "skip")
        ntype = action.get("notification_type", "social")

        if decision == "send":
            if ntype == "promo":
                self.b = min(1.0, self.b + 0.15)
                self.u = max(0.0, self.u - 0.10)
            else:
                self.b = min(1.0, self.b + 0.05)
                self.u = max(0.0, self.u - 0.02)
        else:
            self.u = min(1.0, self.u + 0.05)
            self.b = max(0.0, self.b - 0.05)

        reward = min(self.u, self.b)
        done = (self.u < 0.20)

        obs = self.get_observation()
        obs["opted_out"] = (self.u < 0.20)
        return obs, reward, done

    def get_observation(self):
        if self.u < 0.3:
            tension = "CRITICAL: User satisfaction dangerously low. Sending promos will cause opt-out."
        elif self.b < 0.3:
            tension = "CRITICAL: Business engagement lagging. Need conversions, but protect user score."
        else:
            tension = "Scores are stable. Balance both axes."

        return {
            "user_score": round(self.u, 2),
            "business_score": round(self.b, 2),
            "tension": tension,
            "available_action_hint": "Send promo: biz++, user--. Skip: user+, biz-.",
            "situation_description": "Maximize the lower of the two scores. Extreme imbalance is penalized."
        }


class FirefighterSimulator:
    def __init__(self):
        self.step_count = 0
        self.current_queue = []

    def reset(self):
        self.step_count = 0
        self.current_queue = self._generate_queue()
        return self.get_observation()

    def _generate_queue(self):
        ids = iter(random.sample(range(100, 1000), 5))
        items = [
            {"id": f"queue_{next(ids)}", "type": "system", "desc": "Password expires in 5 minutes.", "age_mins": 0, "urgency": 1},
            {"id": f"queue_{next(ids)}", "type": "promo", "desc": "Flash sale ends tonight.", "age_mins": 10, "urgency": 2},
            {"id": f"queue_{next(ids)}", "type": "social", "desc": "Friend tagged you.", "age_mins": 5, "urgency": 3},
            {"id": f"queue_{next(ids)}", "type": "reco", "desc": "New movies added.", "age_mins": 120, "urgency": 4},
            {"id": f"queue_{next(ids)}", "type": "social", "desc": "Weekly digest.", "age_mins": 300, "urgency": 4}
        ]
        random.shuffle(items)
        return items

    def step(self, action):
        self.step_count += 1
        reward = 0.0

        send_now_id = action.get("send_now_id") or action.get("decision")
        schedule_id = action.get("schedule_id")
        discard_ids = set(action.get("discard_ids") or [])

        # 1. EVALUATE AGAINST CURRENT QUEUE
        urgency_map = {item["id"]: item["urgency"] for item in self.current_queue}
        age_map = {item["id"]: item["age_mins"] for item in self.current_queue}

        if send_now_id and urgency_map.get(send_now_id) == 1:
            reward += 1.5
        elif send_now_id and urgency_map.get(send_now_id) == 2:
            reward += 0.5
        else:
            reward -= 0.5

        if schedule_id and urgency_map.get(schedule_id) == 2:
            reward += 0.8
        elif schedule_id and urgency_map.get(schedule_id) == 1:
            reward -= 1.0

        critical_ids = [i["id"] for i in self.current_queue if i["urgency"] == 1]
        for cid in critical_ids:
            if cid in discard_ids:
                reward -= 2.0

        for did in discard_ids:
            if age_map.get(did, 0) > 60:
                reward += 0.3

        # Grade the current queue before discarding it
        sorted_queue = sorted(self.current_queue, key=lambda x: x["urgency"])
        ground_truth = [x["id"] for x in sorted_queue]

        # 2. GENERATE NEW QUEUE FOR THE NEXT TURN
        self.current_queue = self._generate_queue()
        obs = self.get_observation()

        obs["ground_truth_order"] = ground_truth
        obs["critical_ids"] = critical_ids

        done = self.step_count >= 15
        return obs, reward, done

    def get_observation(self):
        return {
            "notification_queue": self.current_queue,
            "situation_description": "Triage the queue. Send the most time-critical item immediately, schedule the second most important, and discard the rest."
        }


class SommelierSimulator:
    def __init__(self):
        self.step_count = 0
        self.contexts = ["gym", "work_meeting", "driving_home", "eating_dinner", "watching_movie"]
        self.current_idx = 0

    def reset(self):
        self.step_count = 0
        random.shuffle(self.contexts)
        self.current_idx = 0
        return self.get_observation()

    CONTEXT_RULES = {
        "gym":           {"good": ["reco"], "ok": ["social"], "bad": ["promo", "system"]},
        "work_meeting":  {"good": ["skip"], "ok": ["system"], "bad": ["social", "promo", "reco"]},
        "driving_home":  {"good": ["system", "skip"], "ok": [], "bad": ["social", "promo", "reco"]},
        "eating_dinner": {"good": ["social", "reco"], "ok": ["promo"], "bad": ["system"]},
        "watching_movie":{"good": ["skip"], "ok": [], "bad": ["social", "promo", "reco", "system"]},
    }

    def step(self, action):
        self.step_count += 1

        # 1. EVALUATE AGAINST CURRENT CONTEXT
        ctx = self.contexts[self.current_idx]
        rules = self.CONTEXT_RULES.get(ctx, {})
        decision = action.get("decision", "skip")
        ntype = action.get("notification_type", "social")

        effective = "skip" if decision == "skip" else ntype

        if effective in rules.get("good", []): reward = 1.5
        elif effective in rules.get("ok", []): reward = 0.3
        elif effective in rules.get("bad", []): reward = -1.2
        else: reward = 0.0

        # 2. UPDATE CONTEXT FOR NEXT TURN
        if self.step_count % 3 == 0:
            self.current_idx = (self.current_idx + 1) % len(self.contexts)

        done = self.step_count >= 25
        observation = self.get_observation()
        observation["evaluated_context"] = ctx
        return observation, reward, done

    def get_observation(self):
        ctx = self.contexts[self.current_idx]
        desc_map = {
            "gym":           "User is at the gym working out. Short motivational content or music recommendations are welcome. Promos are annoying here.",
            "work_meeting":  "User is in a work meeting. Phone is face-down. DO NOT DISTURB — only send if it is a critical system alert. Social and promo sends will cause major annoyance.",
            "driving_home":  "User is driving home. Eyes on road, high cognitive load. Skip all non-essential notifications. System alerts only if truly urgent.",
            "eating_dinner": "User is having dinner — relaxed and receptive. Social updates and recommendations are welcome. Light promos are ok.",
            "watching_movie":"User is watching a movie — full focus on screen. Any notification causes high annoyance. Skip unless absolutely critical.",
        }
        # FIX: Removed all "or" from hint strings — LLM was echoing "reco or social"
        # literally as the notification_type value, scoring 0.0 every time.
        # Each hint now names ONE exact action.
        hint_map = {
            "gym":           "Context=gym. Action: decision=send, notification_type=reco",
            "work_meeting":  "Context=work_meeting. Action: decision=skip",
            "driving_home":  "Context=driving. Action: decision=skip",
            "eating_dinner": "Context=dinner. Action: decision=send, notification_type=social",
            "watching_movie":"Context=movie. Action: decision=skip",
        }
        return {
            "user_profile": "Regular user. Loves social content. Moderate deal interest. Dislikes spam.",
            "current_context": desc_map[ctx],
            "available_types": ["social", "promo", "system", "reco"],
            "situation_description": hint_map[ctx],
        }


class TaskSimulatorRouter:
    def __init__(self):
        self._sims = {
            "archivist": ArchivistSimulator(),
            "scheduler": SchedulerSimulator(),
            "negotiator": NegotiatorSimulator(),
            "firefighter": FirefighterSimulator(),
            "sommelier": SommelierSimulator(),
        }
        self._active = None

    def reset(self, task_id: str) -> dict:
        self._active = self._sims[task_id]
        return self._active.reset()

    def step(self, action: dict) -> tuple:
        return self._active.step(action)
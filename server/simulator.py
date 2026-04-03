"""
simulator.py — UserSimulator: orchestrates PersonaEngine, FatigueEngine, BehaviorEngine.
Owner: Member B

This is the main interface contract with Member A's my_environment.py.

PUBLIC API:
    sim = UserSimulator()
    sim.reset(persona_type, task)       → initial observation dict
    sim.get_observation()               → dict with all 22 state fields + meta
    sim.simulate_response(action)       → outcome string
    sim.compute_reward(action, outcome) → reward dict {"total", "engagement", "retention", "revenue"}
    sim.update_state(action, outcome)   → bool (True = opted_out, episode done)

TASK → PERSONA MAPPING (Doc 1 spec):
    easy   → power_user, 15 steps, fresh start
    medium → rotates: casual(5) → deal_hunter(5) → night_owl(5), 15 steps total
    hard   → social_butterfly, 30 steps, global_fatigue pre-seeded at 0.45

All fields returned by get_observation() match NotificationObservation in models.py.
"""

from __future__ import annotations
import random
from typing import Dict, List, Optional

try:
    from .persona_engine  import PersonaEngine,  PERSONAS
    from .fatigue_engine  import FatigueEngine
    from .behavior_engine import BehaviorEngine
except ImportError:
    from persona_engine  import PersonaEngine,  PERSONAS   # type: ignore
    from fatigue_engine  import FatigueEngine              # type: ignore
    from behavior_engine import BehaviorEngine             # type: ignore

CONTENT_TYPES = ["social", "promo", "system", "reco"]

# Which persona is active at each step in the medium task
# 15 steps: steps 0-4 → casual, 5-9 → deal_hunter, 10-14 → night_owl
MEDIUM_PERSONA_SCHEDULE = (
    [(i, "casual")       for i in range(5)] +
    [(i, "deal_hunter")  for i in range(5, 10)] +
    [(i, "night_owl")    for i in range(10, 15)]
)


class UserSimulator:
    """
    Top-level simulator. Stateful across one episode.

    One instance can run multiple episodes sequentially (call reset() between them).
    """

    def __init__(self):
        self._persona_engine  = PersonaEngine()
        self._fatigue_engine  = FatigueEngine()
        self._behavior_engine = BehaviorEngine()

        # Episode state
        self._task: str             = "easy"
        self._step: int             = 0
        self._opted_out: bool       = False

        # Mutable user state
        self._user_id:              int   = 0
        self._persona_type:         str   = "power_user"
        self._hour:                 int   = 9
        self._day_of_week:          int   = 0
        self._notifs_sent_24h:      int   = 0
        self._notifs_sent_1h:       int   = 0
        self._last_open_hours_ago:  float = 2.0
        self._open_rate_7d:         float = 0.50
        self._app_session_active:   bool  = False
        self._content_freshness:    float = 0.80
        self._pending_content:      List[str] = CONTENT_TYPES[:]
        self._minutes_since_activity: int  = 30

        # Reward tracking
        self._last_reward: float        = 0.0
        self._cumulative_reward: float  = 0.0

        # For medium task persona rotation
        self._medium_schedule = MEDIUM_PERSONA_SCHEDULE

    # ─────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────────────────

    def reset(
        self,
        persona_type: str = "power_user",
        task: str = "easy",
    ) -> None:
        """
        Start a new episode.

        Called by my_environment.py at the start of each episode.
        For 'medium' task, persona_type is ignored (rotation handles it).

        Args:
            persona_type: One of the 5 persona keys (ignored for medium task)
            task: "easy" | "medium" | "hard"
        """
        self._task = task
        self._step = 0
        self._opted_out = False
        self._last_reward = 0.0
        self._cumulative_reward = 0.0
        self._notifs_sent_24h = 0
        self._notifs_sent_1h  = 0
        self._user_id = random.randint(0, 99)

        # ── Assign persona based on task ──────────────────────────────────
        if task == "easy":
            self._persona_type = "power_user"
            initial_fatigue    = 0.0
            self._hour         = random.choice([8, 9, 10, 12, 17, 18])
        elif task == "medium":
            # Medium starts with casual; rotation happens in update_state()
            self._persona_type = "casual"
            initial_fatigue    = random.uniform(0.0, 0.10)
            self._hour         = random.choice([12, 13, 19, 20])
        elif task == "hard":
            self._persona_type = "social_butterfly"
            initial_fatigue    = 0.45   # Pre-fatigued! (Doc 1 spec)
            self._hour         = random.choice([10, 11, 14, 17])
        else:
            self._persona_type = persona_type
            initial_fatigue    = 0.0
            self._hour         = 9

        # ── Initialize engines ────────────────────────────────────────────
        profile = self._persona_engine.set_persona(self._persona_type)
        self._fatigue_engine.reset(profile, initial_global_fatigue=initial_fatigue)

        # ── Derive temporal / behavioral state ────────────────────────────
        self._day_of_week   = random.randint(0, 6)
        self._last_open_hours_ago = (
            random.uniform(1.0, 4.0)  if task == "easy"
            else random.uniform(2.0, 8.0) if task == "hard"
            else random.uniform(1.5, 6.0)
        )
        base_eng = profile["base_engagement"]
        self._open_rate_7d   = max(0.05, min(0.95,
            base_eng + random.uniform(-0.08, 0.08)
        ))
        self._content_freshness      = random.uniform(0.6, 1.0)
        self._pending_content        = CONTENT_TYPES[:]
        self._minutes_since_activity = random.randint(10, 90)

        # Derive dynamic fields
        self._app_session_active = self._persona_engine.compute_app_session_active(
            self._hour,
            self._persona_engine.compute_activity_level(
                self._hour,
                self._fatigue_engine.global_fatigue,
                self._fatigue_engine.consecutive_ignores,
            )
        )

    def get_observation(self) -> Dict:
        """
        Return current state as a dict matching NotificationObservation fields.
        Called by my_environment.py after reset() and each step().
        """
        pe = self._persona_engine
        fe = self._fatigue_engine

        activity_level = pe.compute_activity_level(
            self._hour,
            fe.global_fatigue,
            fe.consecutive_ignores,
        )
        activity_phase = pe.compute_activity_phase(self._hour)
        is_weekend     = self._day_of_week in (5, 6)
        per_type, global_f, consec_ignores = fe.get_state()

        # Compute opt_out_risk_score using a dummy p_open proxy
        # (actual p_open is computed per-action; this uses base engagement as proxy)
        profile = pe.get_profile()
        opt_risk = fe.compute_opt_out_risk(
            p_open    = profile["base_engagement"] * (1.0 - global_f),
            hour      = self._hour,
            notif_type= "social",   # Use social as the proxy type
        )

        return {
            # ── TEMPORAL (5) ─────────────────────────────────────────
            "hour_of_day":                  self._hour,
            "day_of_week":                  self._day_of_week,
            "is_weekend":                   is_weekend,
            "minutes_since_last_activity":  self._minutes_since_activity,
            "activity_phase":               activity_phase,

            # ── USER IDENTITY (2) ─────────────────────────────────────
            "user_id":                      self._user_id,
            "persona_type":                 self._persona_type,

            # ── BEHAVIORAL STATE (4) ──────────────────────────────────
            "activity_level":               activity_level,
            "app_session_active":           self._app_session_active,
            "last_open_hours_ago":          round(self._last_open_hours_ago, 2),
            "consecutive_ignores":          consec_ignores,

            # ── NOTIFICATION HISTORY (3) ──────────────────────────────
            "notifs_sent_1h":               self._notifs_sent_1h,
            "notifs_sent_24h":              self._notifs_sent_24h,
            "open_rate_7d":                 round(self._open_rate_7d, 3),

            # ── PER-TYPE FATIGUE (5) ──────────────────────────────────
            "fatigue_social":               per_type["social"],
            "fatigue_promo":                per_type["promo"],
            "fatigue_system":               per_type["system"],
            "fatigue_reco":                 per_type["reco"],
            "global_fatigue":               global_f,

            # ── CONTENT QUEUE (2) ─────────────────────────────────────
            "content_freshness_score":      round(self._content_freshness, 3),
            "pending_content_types":        list(self._pending_content),

            # ── RISK SIGNAL (1) ───────────────────────────────────────
            "opt_out_risk_score":           opt_risk,

            # ── META (3) ──────────────────────────────────────────────
            "step_count":                   self._step,
            "last_reward":                  round(self._last_reward, 4),
            "episode_cumulative_reward":    round(self._cumulative_reward, 4),
        }

    def simulate_response(self, action) -> str:
        """
        Compute what the user does in response to the agent's action.

        Args:
            action: NotificationAction (has .decision, .notification_type,
                    .urgency, .schedule_delay_mins)

        Returns:
            outcome string: 'opened_and_clicked'|'opened'|'dismissed'|
                            'ignored'|'opted_out'|'skipped'
        """
        pe = self._persona_engine
        fe = self._fatigue_engine

        per_type, global_f, consec_ignores = fe.get_state()
        profile   = pe.get_profile()

        # Compute up-to-date opt_out_risk for this specific action
        # (more accurate than the proxy in get_observation)
        base_p_open = (
            profile["base_engagement"]
            * profile["type_affinity"].get(action.notification_type, 0.80)
            * (1.0 - global_f * 0.5)
        )
        opt_risk = fe.compute_opt_out_risk(
            p_open    = base_p_open,
            hour      = self._hour,
            notif_type= action.notification_type,
        )

        return self._behavior_engine.simulate_outcome(
            persona_profile        = profile,
            hour                   = self._hour,
            day_of_week            = self._day_of_week,
            global_fatigue         = global_f,
            fatigue_per_type       = per_type,
            notif_type             = action.notification_type,
            urgency                = action.urgency,
            decision               = action.decision,
            app_session_active     = self._app_session_active,
            notifs_sent_24h        = self._notifs_sent_24h,
            notifs_sent_1h         = self._notifs_sent_1h,
            consecutive_ignores    = consec_ignores,
            content_freshness      = self._content_freshness,
            opt_out_risk_score     = opt_risk,
        )

    def compute_reward(self, action, outcome: str) -> Dict:
        """
        Compute multi-objective reward for this step.
        Called by my_environment.py BEFORE update_state().

        Returns:
            {"total": float, "engagement": float, "retention": float, "revenue": float}
        """
        pe = self._persona_engine
        fe = self._fatigue_engine

        _, global_f, _ = fe.get_state()
        profile        = pe.get_profile()
        type_affinity  = profile["type_affinity"].get(action.notification_type, 0.80)

        return self._behavior_engine.compute_reward(
            outcome                = outcome,
            decision               = action.decision,
            notif_type             = action.notification_type,
            hour                   = self._hour,
            global_fatigue         = global_f,
            notifs_sent_24h        = self._notifs_sent_24h,
            type_affinity          = type_affinity,
            global_fatigue_before  = global_f,
        )

    def update_state(self, action, outcome: str) -> bool:
        """
        Update all simulator state after a step.
        Called by my_environment.py AFTER compute_reward().

        Returns:
            bool: True if user opted out (episode should end).
        """
        if outcome == "opted_out":
            self._opted_out = True
            return True

        # ── Advance simulated time (+1 hour per step) ─────────────────────
        self._hour = (self._hour + 1) % 24
        if self._hour == 0:
            self._day_of_week = (self._day_of_week + 1) % 7

        self._step += 1

        # ── Update notification counters ──────────────────────────────────
        if action.decision in ("send", "schedule"):
            self._notifs_sent_24h += 1
            self._notifs_sent_1h  += 1
        else:
            # Skip: 1h bucket slowly clears
            self._notifs_sent_1h = max(0, self._notifs_sent_1h - 1)

        # ── Update open rate (rolling 7-day EMA) ──────────────────────────
        if action.decision in ("send", "schedule"):
            opened = outcome in ("opened", "opened_and_clicked")
            self._open_rate_7d = 0.92 * self._open_rate_7d + 0.08 * (1.0 if opened else 0.0)
            self._open_rate_7d = max(0.02, min(0.98, self._open_rate_7d))

            if opened:
                self._last_open_hours_ago  = 0.0
                self._minutes_since_activity = 0
            else:
                self._last_open_hours_ago  += 1.0
                self._minutes_since_activity += 60
        else:
            self._last_open_hours_ago  += 1.0
            self._minutes_since_activity += 60

        # ── Update fatigue engines ─────────────────────────────────────────
        self._fatigue_engine.update(
            action_decision = action.decision,
            notif_type      = action.notification_type,
            outcome         = outcome,
        )

        # ── Content freshness degrades each step ──────────────────────────
        self._content_freshness = max(0.10, self._content_freshness - 0.04)

        # ── Refresh pending content list ──────────────────────────────────
        # Content that was sent degrades in freshness; rotate it out occasionally
        if action.decision in ("send",) and outcome in ("opened_and_clicked", "opened"):
            # Consumed content may drop off the queue
            if action.notification_type in self._pending_content and random.random() < 0.4:
                self._pending_content.remove(action.notification_type)
                if not self._pending_content:
                    self._pending_content = CONTENT_TYPES[:]

        # ── App session: recalculate ──────────────────────────────────────
        activity_level = self._persona_engine.compute_activity_level(
            self._hour,
            self._fatigue_engine.global_fatigue,
            self._fatigue_engine.consecutive_ignores,
        )
        self._app_session_active = self._persona_engine.compute_app_session_active(
            self._hour, activity_level
        )

        # ── Medium task: rotate persona at step boundaries ────────────────
        if self._task == "medium":
            self._rotate_persona_if_needed()

        return False

    # ─────────────────────────────────────────────────────────────────────
    # MEDIUM TASK PERSONA ROTATION
    # ─────────────────────────────────────────────────────────────────────

    def _rotate_persona_if_needed(self) -> None:
        """Check if we need to rotate persona (medium task only)."""
        current_step = self._step
        expected_persona: Optional[str] = None

        for step_idx, persona in self._medium_schedule:
            if current_step == step_idx:
                expected_persona = persona
                break

        if expected_persona and expected_persona != self._persona_type:
            # Persona switch: preserve global fatigue level but reset per-type
            old_global = self._fatigue_engine.global_fatigue
            self._persona_type = expected_persona
            new_profile = self._persona_engine.set_persona(expected_persona)
            # Re-initialize fatigue engine with new profile but carry over some fatigue
            self._fatigue_engine.reset(
                new_profile,
                initial_global_fatigue = old_global * 0.50  # Carry 50% fatigue forward
            )
            # Adjust hour to match new persona's active window
            peak = new_profile["peak_hours"]
            if peak:
                self._hour = random.choice(peak[:3])

    # ─────────────────────────────────────────────────────────────────────
    # HELPER PROPERTIES (for grader / environment access)
    # ─────────────────────────────────────────────────────────────────────

    @property
    def global_fatigue(self) -> float:
        return self._fatigue_engine.global_fatigue

    @property
    def fatigue_per_type(self) -> Dict[str, float]:
        return self._fatigue_engine.per_type

    @property
    def opted_out(self) -> bool:
        return self._opted_out

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def persona_type(self) -> str:
        return self._persona_type

    def set_last_reward(self, reward: float) -> None:
        self._last_reward = reward
        self._cumulative_reward += reward

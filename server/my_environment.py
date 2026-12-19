"""
server/my_environment.py - Core OpenEnv Environment class.

═══════════════════════════════════════════════════════════════
DEFINITIVE ARCHITECTURE — READ BEFORE EDITING
═══════════════════════════════════════════════════════════════

RULE 1 — SINGLETON STATE (Thread-Pool Trap)
  OpenEnv's FastAPI server runs /reset and /step inside a thread-pool
  executor (run_in_executor). It frequently constructs fresh
  NotificationEnvironment instances per request. Any state on `self`
  is silently lost between calls.
  FIX: ALL mutable state lives in module-level globals (_ROUTER,
  _CURRENT_TASK, _STEP_COUNT, etc.). NotificationEnvironment is a
  stateless thin shell. Never move state back to `self`.

RULE 2 — STEP() RETURN SIGNATURE (The source of the 500 errors)
  http_server.py line 639:
      return StepResponse(**serialize_observation(observation))
  serialize_observation() calls observation.model_dump() on whatever
  step() returns. It expects a single NotificationObservation object.
  A tuple has no .model_dump() → AttributeError → 500.
  FIX: step() returns ONLY the NotificationObservation. Reward and
  OpenEnv 0.3 consumes `reward` and `done`; `last_reward` is retained
  as an application compatibility field. Both reward fields must match.

RULE 3 — REWARD PROPAGATION (Zero is not Falsy)
  Always use `if reward is None:` — never `if not reward:`.
  0.0 is a valid, meaningful reward and must never be skipped.

RULE 4 — TIME-MACHINE FIX (in simulator.py)
  Firefighter and Sommelier grade the action against the state/queue
  the agent SAW, then generate the new state for the next step.

RULE 5 — DYNAMIC ID INJECTION (in inference.py)
  Real queue IDs are injected into the LLM prompt directly so the
  model cannot hallucinate placeholder IDs like `n1` or `q1`.

RULE 6 — NO get_observation() ON ROUTER (The source of the done-state 500)
  TaskSimulatorRouter has no get_observation() method. Calling it when
  _IS_DONE is True raises AttributeError → 500 Internal Server Error.
  FIX: When _IS_DONE, read the last known obs from _EPISODE_HISTORY.
  The state() endpoint uses the same safe fallback.
"""

from openenv.core.env_server.interfaces import Environment
if __package__ == "server":
    from models import NotificationAction, NotificationObservation
else:
    from ..models import NotificationAction, NotificationObservation
from .simulator import TaskSimulatorRouter
from .grader import (
    grade_archivist,
    grade_scheduler,
    grade_negotiator,
    grade_firefighter,
    grade_sommelier,
)

# ── Task configuration ────────────────────────────────────────────────────────
TASK_CONFIG = {
    "archivist":   {"max_steps": 20},
    "scheduler":   {"max_steps": 35},
    "negotiator":  {"max_steps": 20},
    "firefighter": {"max_steps": 15},
    "sommelier":   {"max_steps": 25},
}

GRADERS = {
    "archivist":   grade_archivist,
    "scheduler":   grade_scheduler,
    "negotiator":  grade_negotiator,
    "firefighter": grade_firefighter,
    "sommelier":   grade_sommelier,
}

# ── MODULE-LEVEL SINGLETON STATE (Rule 1) ─────────────────────────────────────
_ROUTER            = TaskSimulatorRouter()
_CURRENT_TASK: str        = "archivist"
_STEP_COUNT: int          = 0
_CUMULATIVE_REWARD: float = 0.0
_EPISODE_HISTORY: list    = []
_IS_DONE: bool            = False
# Cache the last good obs_dict so state() and the done-guard never call
# _ROUTER.get_observation() (which does not exist on TaskSimulatorRouter).
_LAST_OBS_DICT: dict      = {}


class NotificationEnvironment(Environment):
    """
    Stateless thin shell. All episode state is in module-level globals.
    Safe to reconstruct on every HTTP request.
    """

    # ── RESET ─────────────────────────────────────────────────────────────────
    def reset(self, task: str = "archivist", **kwargs) -> NotificationObservation:
        global _CURRENT_TASK, _STEP_COUNT, _CUMULATIVE_REWARD, _EPISODE_HISTORY, \
               _IS_DONE, _LAST_OBS_DICT

        # OpenEnv framework passes task inside an options dict
        options = kwargs.get("options", {})
        if isinstance(options, dict) and "task" in options:
            task = options["task"]
        if task not in TASK_CONFIG:
            task = "archivist"

        _CURRENT_TASK      = task
        _STEP_COUNT        = 0
        _CUMULATIVE_REWARD = 0.0
        _EPISODE_HISTORY   = []
        _IS_DONE           = False

        obs_dict = _ROUTER.reset(_CURRENT_TASK)
        obs_dict.setdefault("step_count",               0)
        obs_dict.setdefault("last_reward",              0.0)
        obs_dict["reward"] = 0.0
        obs_dict.setdefault("episode_cumulative_reward", 0.0)
        obs_dict.setdefault("done",                     False)

        _LAST_OBS_DICT = obs_dict.copy()
        return NotificationObservation(**obs_dict)

    # ── STEP (Rule 2) ─────────────────────────────────────────────────────────
    def step(self, action: NotificationAction) -> NotificationObservation:
        """
        CRITICAL: Returns ONLY a NotificationObservation — not a tuple.

        The OpenEnv framework (http_server.py line 639) calls:
            serialize_observation(observation)
        which immediately calls observation.model_dump(). Returning a
        tuple here causes AttributeError: 'tuple' has no attribute
        'model_dump' → 500 Internal Server Error.

        Reward and done are embedded in the observation's fields:
            obs.last_reward  — reward for this step
            obs.done         — episode termination flag
        The framework reads these from the serialised JSON dict.
        """
        global _STEP_COUNT, _CUMULATIVE_REWARD, _EPISODE_HISTORY, _IS_DONE, _LAST_OBS_DICT

        # FIX (Rule 6): If episode is already done, return the last cached obs.
        # The old code called _ROUTER.get_observation() which does NOT EXIST on
        # TaskSimulatorRouter — that caused the AttributeError → 500.
        if _IS_DONE:
            terminal = _LAST_OBS_DICT.copy()
            terminal.update({
                "step_count":               _STEP_COUNT,
                "last_reward":              0.0,
                "reward":                   0.0,
                "episode_cumulative_reward": _CUMULATIVE_REWARD,
                "done":                     True,
            })
            return NotificationObservation(**terminal)

        # Serialise Pydantic action model → plain dict
        if hasattr(action, "model_dump"):
            action_dict = action.model_dump()
        else:
            action_dict = action.dict()

        # Step the singleton simulator
        obs_dict, reward, sim_done = _ROUTER.step(action_dict)

        # Rule 3: never treat 0.0 as falsy
        if reward is None:
            reward = 0.0
        reward = float(reward)

        _CUMULATIVE_REWARD += reward
        _STEP_COUNT        += 1

        max_steps = TASK_CONFIG[_CURRENT_TASK]["max_steps"]
        done      = bool(sim_done) or (_STEP_COUNT >= max_steps)
        _IS_DONE  = done

        # Pack reward and done INTO the observation (framework reads from here)
        obs_dict["step_count"]               = _STEP_COUNT
        obs_dict["last_reward"]              = reward
        obs_dict["reward"]                   = reward
        obs_dict["episode_cumulative_reward"] = _CUMULATIVE_REWARD
        obs_dict["done"]                     = done

        # Cache for the done-guard and state() endpoint
        _LAST_OBS_DICT = obs_dict.copy()

        # Record for grader
        _EPISODE_HISTORY.append({
            "step":      _STEP_COUNT,
            "action":    action_dict,
            "reward":    reward,
            "obs_after": obs_dict.copy(),
        })

        # Return ONLY the observation — NOT a tuple
        return NotificationObservation(**obs_dict)

    # ── STATE (/state endpoint) ───────────────────────────────────────────────
    def state(self) -> NotificationObservation:
        # FIX: use cached _LAST_OBS_DICT — never call _ROUTER.get_observation()
        obs_dict = _LAST_OBS_DICT.copy()
        obs_dict.update({
            "step_count":               _STEP_COUNT,
            "last_reward":              0.0,
            "reward":                   0.0,
            "episode_cumulative_reward": _CUMULATIVE_REWARD,
            "done":                     _IS_DONE,
        })
        return NotificationObservation(**obs_dict)

    # ── GRADE ─────────────────────────────────────────────────────────────────
    def grade(self) -> dict:
        fn = GRADERS.get(_CURRENT_TASK)
        if fn is None:
            return {"score": 0.0, "breakdown": {"error": "unknown_task"}}
        max_steps = TASK_CONFIG[_CURRENT_TASK]["max_steps"]
        return fn(
            _EPISODE_HISTORY,
            _CUMULATIVE_REWARD,
            _STEP_COUNT,
            max_steps,
        )
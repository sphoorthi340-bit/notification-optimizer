

import sys
import os
import types

sys.path.insert(0, '.')
sys.path.insert(0, 'server')

# ── Mock external packages if not installed ───────────────────────────────────
# This lets the smoke test run even before `pip install pydantic anthropic`.
# The test checks logic, not whether packages are installed.

if 'anthropic' not in sys.modules:
    try:
        import anthropic
    except ImportError:
        _mock_anthropic = types.ModuleType('anthropic')
        _mock_anthropic.Anthropic = lambda **kw: None
        sys.modules['anthropic'] = _mock_anthropic

if 'pydantic' not in sys.modules:
    try:
        import pydantic
    except ImportError:
        # Build a minimal pydantic mock so models.py can be imported
        _pydantic = types.ModuleType('pydantic')

        class _BaseModel:
            def __init__(self, **kw):
                for k, v in kw.items():
                    setattr(self, k, v)
            def dict(self):
                return {k: v for k, v in self.__dict__.items()
                        if not k.startswith('_')}

        def _Field(default=None, **kw):
            return default

        def _validator(*args, **kw):
            def decorator(fn): return fn
            return decorator

        _pydantic.BaseModel = _BaseModel
        _pydantic.Field = _Field
        _pydantic.validator = _validator
        sys.modules['pydantic'] = _pydantic

# ─────────────────────────────────────────────────────────────────────────────
# TRACKING
# ─────────────────────────────────────────────────────────────────────────────

passed = 0
failed = 0

def check(condition, test_name, expected, got):
    global passed, failed
    if condition:
        print(f"  PASS | {test_name}")
        print(f"         expected: {expected}")
        print(f"         got     : {got}")
        passed += 1
    else:
        print(f"  FAIL | {test_name}")
        print(f"         expected: {expected}")
        print(f"         got     : {got}")
        failed += 1

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
section("1. IMPORTS")

try:
    from server.simulator import UserSimulator
    print("  PASS | UserSimulator imported successfully")
    passed += 1
except Exception as e:
    print(f"  FAIL | Could not import UserSimulator: {e}")
    print("         Fix: make sure server/__init__.py exists")
    sys.exit(1)   # cannot continue without this

try:
    from llm_agent import rule_based_policy
    print("  PASS | rule_based_policy imported successfully")
    passed += 1
except Exception as e:
    print(f"  FAIL | Could not import rule_based_policy: {e}")
    print("         Fix: make sure llm_agent.py is in the root folder")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — SIMULATOR RESET
# ─────────────────────────────────────────────────────────────────────────────
section("2. SIMULATOR RESET")

sim = UserSimulator()

# easy task must start with power_user
sim.reset(task='easy')
check(
    sim.persona_type == 'power_user',
    "easy task starts with power_user persona",
    expected = "power_user",
    got      = sim.persona_type
)

# hard task must start with social_butterfly
sim.reset(task='hard')
check(
    sim.persona_type == 'social_butterfly',
    "hard task starts with social_butterfly persona",
    expected = "social_butterfly",
    got      = sim.persona_type
)

# hard task must start with elevated fatigue (spec: ~0.45)
check(
    sim.global_fatigue >= 0.20,
    "hard task starts with elevated fatigue (pre-seeded)",
    expected = ">= 0.20",
    got      = round(sim.global_fatigue, 4)
)

# medium task must start with casual
sim.reset(task='medium')
check(
    sim.persona_type == 'casual',
    "medium task starts with casual persona",
    expected = "casual",
    got      = sim.persona_type
)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — OBSERVATION HAS ALL REQUIRED FIELDS
# ─────────────────────────────────────────────────────────────────────────────
section("3. OBSERVATION FIELDS (22 required)")

sim.reset(task='easy')
obs = sim.get_observation()

REQUIRED_FIELDS = [
    "hour_of_day", "day_of_week", "is_weekend",
    "minutes_since_last_activity", "activity_phase",
    "user_id", "persona_type",
    "activity_level", "app_session_active",
    "last_open_hours_ago", "consecutive_ignores",
    "notifs_sent_1h", "notifs_sent_24h", "open_rate_7d",
    "fatigue_social", "fatigue_promo",
    "fatigue_system", "fatigue_reco", "global_fatigue",
    "content_freshness_score", "pending_content_types",
    "opt_out_risk_score",
]

missing = [f for f in REQUIRED_FIELDS if f not in obs]
check(
    len(missing) == 0,
    f"all {len(REQUIRED_FIELDS)} required fields present in observation",
    expected = "no missing fields",
    got      = f"missing: {missing}" if missing else "none missing"
)

# Check field value ranges
check(
    0 <= obs['hour_of_day'] <= 23,
    "hour_of_day is in valid range",
    expected = "0 to 23",
    got      = obs['hour_of_day']
)

check(
    0 <= obs['global_fatigue'] <= 1.0,
    "global_fatigue is in valid range",
    expected = "0.0 to 1.0",
    got      = obs['global_fatigue']
)

check(
    obs['activity_level'] in ('active', 'passive', 'away', 'asleep'),
    "activity_level is a valid string",
    expected = "one of: active, passive, away, asleep",
    got      = obs['activity_level']
)

check(
    obs['activity_phase'] in ('morning', 'afternoon', 'evening', 'night'),
    "activity_phase is a valid string",
    expected = "one of: morning, afternoon, evening, night",
    got      = obs['activity_phase']
)

check(
    isinstance(obs['is_weekend'], bool),
    "is_weekend is a boolean",
    expected = "True or False",
    got      = f"{obs['is_weekend']} (type: {type(obs['is_weekend']).__name__})"
)

check(
    isinstance(obs['pending_content_types'], list),
    "pending_content_types is a list",
    expected = "a list",
    got      = f"{obs['pending_content_types']}"
)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — SIMULATE RESPONSE RETURNS VALID OUTCOMES
# ─────────────────────────────────────────────────────────────────────────────
section("4. SIMULATE RESPONSE")

class Action:
    def __init__(self, decision, notif_type, urgency):
        self.decision = decision
        self.notification_type = notif_type
        self.urgency = urgency
        self.schedule_delay_mins = 0
    def dict(self):
        return vars(self)

VALID_OUTCOMES = {
    'opened_and_clicked', 'opened', 'dismissed',
    'ignored', 'opted_out', 'skipped'
}

sim.reset(task='easy')

# skip action must ALWAYS return 'skipped' — no randomness here
skip_action = Action('skip', 'social', 'low')
outcome = sim.simulate_response(skip_action)
check(
    outcome == 'skipped',
    "decision=skip always returns 'skipped' (deterministic)",
    expected = "skipped",
    got      = outcome
)

# send action must return one of the 5 valid outcomes
send_action = Action('send', 'social', 'low')
outcome = sim.simulate_response(send_action)
check(
    outcome in VALID_OUTCOMES,
    "decision=send returns a valid outcome",
    expected = f"one of: {VALID_OUTCOMES}",
    got      = outcome
)

# run 20 sends and check every single one is valid (catches intermittent bugs)
sim.reset(task='easy')
bad_outcomes = []
for i in range(20):
    a = Action('send', 'social', 'low')
    o = sim.simulate_response(a)
    if o not in VALID_OUTCOMES:
        bad_outcomes.append(f"step {i}: '{o}'")
    sim.update_state(a, o)

check(
    len(bad_outcomes) == 0,
    "all 20 sends return valid outcomes",
    expected = "zero invalid outcomes",
    got      = f"{len(bad_outcomes)} invalid" if bad_outcomes else "all valid"
)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — REWARD VALUES MAKE SENSE
# ─────────────────────────────────────────────────────────────────────────────
section("5. REWARD VALUES")

sim.reset(task='easy')
action = Action('send', 'social', 'low')

# opened_and_clicked must give positive reward
reward = sim.compute_reward(action, 'opened_and_clicked')

check(
    'total' in reward and 'engagement' in reward
    and 'retention' in reward and 'revenue' in reward,
    "compute_reward returns all 4 keys",
    expected = "keys: total, engagement, retention, revenue",
    got      = list(reward.keys())
)

check(
    isinstance(reward['total'], float),
    "reward['total'] is a float",
    expected = "float",
    got      = f"{reward['total']} (type: {type(reward['total']).__name__})"
)

check(
    reward['total'] > 0,
    "opened_and_clicked gives POSITIVE reward",
    expected = "> 0",
    got      = reward['total']
)

# opted_out must give very negative reward
reward_bad = sim.compute_reward(action, 'opted_out')
check(
    reward_bad['total'] < -1.0,
    "opted_out gives VERY NEGATIVE reward",
    expected = "< -1.0",
    got      = reward_bad['total']
)

# skip when fatigue is high must give non-negative reward (smart skip)
sim.reset(task='hard')   # hard task starts with high fatigue
skip_action = Action('skip', 'social', 'low')
reward_skip = sim.compute_reward(skip_action, 'skipped')
check(
    reward_skip['total'] >= 0,
    "smart skip (high fatigue) gives non-negative reward",
    expected = ">= 0.0",
    got      = reward_skip['total']
)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — UPDATE STATE WORKS CORRECTLY
# ─────────────────────────────────────────────────────────────────────────────
section("6. UPDATE STATE")

sim.reset(task='easy')
action = Action('send', 'social', 'low')

# Normal outcome — must return False (episode continues)
done = sim.update_state(action, 'opened_and_clicked')
check(
    done == False,
    "update_state returns False for normal outcome",
    expected = "False",
    got      = done
)

# Hour must advance by 1 each step
sim.reset(task='easy')
obs_before = sim.get_observation()
hour_before = obs_before['hour_of_day']
sim.update_state(Action('send', 'social', 'low'), 'opened')
obs_after = sim.get_observation()
hour_after = obs_after['hour_of_day']
check(
    hour_after == (hour_before + 1) % 24,
    "hour_of_day advances by 1 each step",
    expected = f"{(hour_before + 1) % 24}",
    got      = hour_after
)

# opted_out must return True (episode ends)
done = sim.update_state(action, 'opted_out')
check(
    done == True,
    "update_state returns True when user opts out",
    expected = "True",
    got      = done
)

# notifs_sent_24h must increase after a send
sim.reset(task='easy')
obs_before = sim.get_observation()
count_before = obs_before['notifs_sent_24h']
sim.update_state(Action('send', 'social', 'low'), 'opened')
obs_after = sim.get_observation()
count_after = obs_after['notifs_sent_24h']
check(
    count_after == count_before + 1,
    "notifs_sent_24h increments by 1 after each send",
    expected = f"{count_before + 1}",
    got      = count_after
)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — RULE BASED POLICY MAKES SENSIBLE DECISIONS
# ─────────────────────────────────────────────────────────────────────────────
section("7. RULE BASED POLICY DECISIONS")

def make_obs(persona, hour, fatigue, consecutive_ignores=0,
             notifs_1h=0, notifs_24h=0, activity='active'):
    return {
        'persona_type':          persona,
        'hour_of_day':           hour,
        'global_fatigue':        fatigue,
        'activity_level':        activity,
        'consecutive_ignores':   consecutive_ignores,
        'notifs_sent_1h':        notifs_1h,
        'notifs_sent_24h':       notifs_24h,
        'opt_out_risk_score':    fatigue * 0.5,
        'fatigue_social':        fatigue * 0.3,
        'fatigue_promo':         fatigue * 0.5,
        'fatigue_system':        fatigue * 0.2,
        'fatigue_reco':          fatigue * 0.3,
        'app_session_active':    False,
        'content_freshness_score': 0.8,
        'pending_content_types': ['social', 'promo', 'system', 'reco'],
    }

# Test 1: power_user at 9AM, low fatigue → must SEND
obs = make_obs('power_user', hour=9, fatigue=0.1)
action, reasoning = rule_based_policy(obs)
check(
    action.decision == 'send',
    "power_user at 9AM, low fatigue → decision is 'send'",
    expected = "send",
    got      = action.decision
)

# Test 2: any persona at 3AM → must NOT send (bad hour)
obs = make_obs('power_user', hour=3, fatigue=0.1)
action, reasoning = rule_based_policy(obs)
check(
    action.decision in ('skip', 'schedule'),
    "any persona at 3AM → decision is 'skip' or 'schedule' (bad hour)",
    expected = "skip or schedule",
    got      = action.decision
)

# Test 3: high global fatigue (0.70) → must NOT send
obs = make_obs('casual', hour=12, fatigue=0.70)
action, reasoning = rule_based_policy(obs)
check(
    action.decision in ('skip', 'schedule'),
    "high fatigue (0.70) → decision is 'skip' or 'schedule'",
    expected = "skip or schedule",
    got      = action.decision
)

# Test 4: night_owl at 9AM → must skip (morning frustration window)
obs = make_obs('night_owl', hour=9, fatigue=0.1)
action, reasoning = rule_based_policy(obs)
check(
    action.decision == 'skip',
    "night_owl at 9AM → decision is 'skip' (morning penalty)",
    expected = "skip",
    got      = action.decision
)

# Test 5: deal_hunter → preferred type must be 'promo'
obs = make_obs('deal_hunter', hour=9, fatigue=0.05)
action, reasoning = rule_based_policy(obs)
check(
    action.notification_type == 'promo',
    "deal_hunter → sends 'promo' type (their preferred content)",
    expected = "promo",
    got      = action.notification_type
)

# Test 6: social_butterfly → preferred type must be 'social'
obs = make_obs('social_butterfly', hour=14, fatigue=0.05)
action, reasoning = rule_based_policy(obs)
check(
    action.notification_type == 'social',
    "social_butterfly → sends 'social' type (their preferred content)",
    expected = "social",
    got      = action.notification_type
)

# Test 7: too many notifications (8+) → must skip
obs = make_obs('power_user', hour=10, fatigue=0.1, notifs_24h=8)
action, reasoning = rule_based_policy(obs)
check(
    action.decision in ('skip', 'schedule'),
    "notifs_sent_24h=8 → skip or schedule (daily cap)",
    expected = "skip or schedule",
    got      = action.decision
)

# Test 8: reasoning must never be empty
obs = make_obs('power_user', hour=9, fatigue=0.1)
action, reasoning = rule_based_policy(obs)
check(
    isinstance(reasoning, str) and len(reasoning) > 0,
    "rule_based_policy always returns a non-empty reasoning string",
    expected = "non-empty string",
    got      = f"'{reasoning[:60]}...'" if len(reasoning) > 60 else f"'{reasoning}'"
)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — FULL EPISODE (3 tasks, checks reward accumulates correctly)
# ─────────────────────────────────────────────────────────────────────────────
section("8. FULL EPISODE RUN")

MAX_STEPS = {'easy': 15, 'medium': 15, 'hard': 30}

for task in ['easy', 'medium', 'hard']:
    sim.reset(task=task)
    max_s       = MAX_STEPS[task]
    cum_reward  = 0.0
    step_count  = 0
    done        = False

    while not done and step_count < max_s:
        obs    = sim.get_observation()
        action_obj, _ = rule_based_policy(obs)
        outcome = sim.simulate_response(action_obj)
        reward  = sim.compute_reward(action_obj, outcome)
        done    = sim.update_state(action_obj, outcome)
        sim.set_last_reward(reward['total'])
        cum_reward += reward['total']
        step_count += 1

    check(
        step_count > 0,
        f"[{task}] episode ran at least 1 step",
        expected = "> 0 steps",
        got      = f"{step_count} steps"
    )

    check(
        step_count <= max_s,
        f"[{task}] episode did not exceed max_steps",
        expected = f"<= {max_s}",
        got      = step_count
    )

    check(
        isinstance(cum_reward, float),
        f"[{task}] cumulative reward is a float",
        expected = "float",
        got      = f"{cum_reward:.4f} (type: {type(cum_reward).__name__})"
    )

    # final observation must reflect correct step count
    final_obs = sim.get_observation()
    check(
        final_obs['step_count'] == step_count,
        f"[{task}] step_count in observation matches actual steps run",
        expected = step_count,
        got      = final_obs['step_count']
    )

    print(f"         cumulative_reward = {cum_reward:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# FINAL RESULT
# ─────────────────────────────────────────────────────────────────────────────
total = passed + failed
print(f"\n{'='*60}")
print(f"  RESULTS: {passed}/{total} checks passed, {failed}/{total} failed")
print(f"{'='*60}")

if failed == 0:
    print("\n  ALL CHECKS PASSED — smoke test complete.\n")
    sys.exit(0)
else:
    print(f"\n  {failed} CHECK(S) FAILED — fix the issues above before handing off.\n")
    sys.exit(1)   # non-zero exit = failure (detected by CI tools and teammates)
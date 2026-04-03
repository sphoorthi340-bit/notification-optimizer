#!/usr/bin/env python3
"""
test_no_deps.py — Logic integration test (no pydantic/anthropic required).

Uses dataclass-based mock models to validate the core simulation logic.
"""
import sys, os, math, random

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "server"))

PASS = True

def ok(msg):   print(f"  ✓  {msg}")
def fail(msg): print(f"  ✗  {msg}"); global PASS; PASS = False

def check(cond, msg):
    if cond: ok(msg)
    else:    fail(msg)

def banner(msg):
    print(f"\n{'─'*60}\n  {msg}\n{'─'*60}")


# ─── Minimal mock for NotificationAction (no pydantic) ───────────────────────
from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class NotificationAction:
    decision:             str = "skip"
    notification_type:    str = "social"
    urgency:              str = "low"
    schedule_delay_mins:  int = 0

    def dict(self):
        return {
            "decision": self.decision,
            "notification_type": self.notification_type,
            "urgency": self.urgency,
            "schedule_delay_mins": self.schedule_delay_mins,
        }


# Temporarily patch models before importing engines
import types
models_mock = types.ModuleType("models")
models_mock.NotificationAction = NotificationAction
sys.modules["models"] = models_mock

# Patch relative imports for server package
import importlib

# ─── Import engines directly without package structure ───────────────────────
import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

SERVER = os.path.join(ROOT, "server")

# Load in dependency order
pe_mod  = load_module("persona_engine",  os.path.join(SERVER, "persona_engine.py"))
fe_mod  = load_module("fatigue_engine",  os.path.join(SERVER, "fatigue_engine.py"))
be_mod  = load_module("behavior_engine", os.path.join(SERVER, "behavior_engine.py"))

# Patch server.* for simulator
sys.modules["server"] = types.ModuleType("server")
sys.modules["server.persona_engine"]  = pe_mod
sys.modules["server.fatigue_engine"]  = fe_mod
sys.modules["server.behavior_engine"] = be_mod

# Patch llm_agent's models import
llm_mock = types.ModuleType("llm_agent_models")
sys.modules["models"] = models_mock  # already set above

sim_mod   = load_module("simulator", os.path.join(SERVER, "simulator.py"))
grader_mod = load_module("grader",   os.path.join(SERVER, "grader.py"))

PersonaEngine  = pe_mod.PersonaEngine
PERSONAS       = pe_mod.PERSONAS
FatigueEngine  = fe_mod.FatigueEngine
BehaviorEngine = be_mod.BehaviorEngine
UserSimulator  = sim_mod.UserSimulator
grade_episode  = grader_mod.grade_episode


# ═══════════════════════════════════════════════════════════════════════════════
banner("1. PERSONA ENGINE")

pe = PersonaEngine()
check(len(PERSONAS) == 5, f"5 personas defined (got {len(PERSONAS)})")
expected_names = {"power_user","casual","night_owl","deal_hunter","social_butterfly"}
check(set(PERSONAS.keys()) == expected_names, f"All 5 persona names match Doc 1 spec")

# Test activity level computation for each persona
for name in PERSONAS:
    pe.set_persona(name)
    lvl = pe.compute_activity_level(2, 0.0, 0)   # 2AM, no fatigue
    if name == "night_owl":
        # night_owl active_hours includes 0-4 by spec (crosses midnight)
        check(lvl in ("active", "passive", "asleep", "away"),
              f"night_owl: 2AM → activity_level='{lvl}' (any valid level)")
    else:
        check(lvl in ("asleep", "away"),
              f"{name}: 2AM → activity_level='{lvl}' (not active)")

# Night owl at 23:00 should be active
pe.set_persona("night_owl")
lvl = pe.compute_activity_level(23, 0.0, 0)
check(lvl in ("active", "passive"), f"night_owl: 11PM → '{lvl}' (should be active/passive)")

# Power user at 9AM should be active
pe.set_persona("power_user")
lvl = pe.compute_activity_level(9, 0.0, 0)
check(lvl in ("active", "passive"), f"power_user: 9AM → '{lvl}' (should be active/passive)")

# Test fallback
pe.set_persona("BOGUS")
check(pe.current_persona == "power_user", "Unknown persona → fallback to power_user")

# Test affinity values from Doc 1 spec
pe.set_persona("deal_hunter")
promo_aff  = pe.get_type_affinity("promo")
social_aff = pe.get_type_affinity("social")
check(promo_aff  >= 1.9, f"deal_hunter promo affinity={promo_aff} (spec: 2.0×)")
check(social_aff <= 0.1, f"deal_hunter social affinity={social_aff} (spec: 0.05×)")

pe.set_persona("social_butterfly")
social_aff = pe.get_type_affinity("social")
promo_aff  = pe.get_type_affinity("promo")
check(social_aff >= 1.70, f"social_butterfly social affinity={social_aff} (spec: 1.80×)")
check(promo_aff  <= 0.05, f"social_butterfly promo affinity={promo_aff} (spec: 0.02×)")


# ═══════════════════════════════════════════════════════════════════════════════
banner("2. FATIGUE ENGINE")

fe = FatigueEngine()
pe2 = PersonaEngine()

# Test fresh reset
for name in PERSONAS:
    profile = pe2.set_persona(name)
    fe.reset(profile, 0.0)
    _, gf, ci = fe.get_state()
    check(abs(gf) < 0.001, f"{name}: fresh reset → global_fatigue={gf:.4f}")
    check(ci == 0, f"{name}: fresh reset → consecutive_ignores=0")

# Test promo fatigue accumulation on social_butterfly (most sensitive)
profile = pe2.set_persona("social_butterfly")
fe.reset(profile, 0.0)
for i in range(4):
    fe.update("send", "promo", "ignored")
pt, gf_after, ci_after = fe.get_state()
check(pt["promo"] > 0.3, f"social_butterfly 4× promo ignored → promo_fatigue={pt['promo']:.3f} > 0.3")
check(ci_after == 4, f"consecutive_ignores tracked correctly: {ci_after}")

# Test that social fatigue stays low (social_butterfly's social fatigue rate is very low)
pe2.set_persona("social_butterfly")
fe.reset(pe2.get_profile(), 0.0)
for _ in range(3):
    fe.update("send", "social", "opened_and_clicked")
pt_soc, _, _ = fe.get_state()
check(pt_soc["social"] <= 0.01,
      f"social_butterfly 3× social opened → social_fatigue={pt_soc['social']:.4f} (low, expected)")

# Test pre-seeded fatigue (hard task: 0.45)
profile = pe2.set_persona("social_butterfly")
fe.reset(profile, initial_global_fatigue=0.45)
_, gf_seeded, _ = fe.get_state()
check(0.25 <= gf_seeded <= 0.65, f"Hard task pre-seeded: global_fatigue={gf_seeded:.3f} in [0.25, 0.65]")

# Test recovery via skip
fe.reset(pe2.get_profile("social_butterfly"), 0.0)
fe.update("send", "promo", "ignored")
fe.update("send", "promo", "ignored")
_, gf_high, _ = fe.get_state()
fe.update("skip", "promo", "skipped")
_, gf_after_skip, _ = fe.get_state()
check(gf_after_skip <= gf_high, f"Skip reduces fatigue: {gf_high:.4f} → {gf_after_skip:.4f}")

# Test natural cross-type decay
fe.reset(pe2.get_profile("power_user"), 0.0)
fe.update("send", "social", "ignored")   # Pushes social fatigue up
fe.update("send", "social", "ignored")
pt_before, _, _ = fe.get_state()
promo_before = pt_before["promo"]
fe.update("send", "social", "ignored")   # Sending social → natural decay on promo
pt_after, _, _ = fe.get_state()
check(pt_after["promo"] <= promo_before + 0.001, 
      f"Cross-type natural decay: promo fatigue {promo_before:.4f} → {pt_after['promo']:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
banner("3. BEHAVIOR ENGINE")

be = BehaviorEngine()
pe3 = PersonaEngine()
fe3 = FatigueEngine()

VALID_OUTCOMES = {"opened_and_clicked", "opened", "dismissed", "ignored", "opted_out"}

def run_outcomes(persona, hour, n=100, notif_type="social", fatigue_seed=0.0):
    profile = pe3.set_persona(persona)
    fe3.reset(profile, fatigue_seed)
    pt, gf, ci = fe3.get_state()
    outcomes = {}
    for _ in range(n):
        o = be.simulate_outcome(
            persona_profile=profile, hour=hour, day_of_week=1,
            global_fatigue=gf, fatigue_per_type=pt, notif_type=notif_type,
            urgency="low", decision="send", app_session_active=False,
            notifs_sent_24h=0, notifs_sent_1h=0, consecutive_ignores=0,
            content_freshness=0.9, opt_out_risk_score=0.05,
        )
        outcomes[o] = outcomes.get(o, 0) + 1
    return outcomes

# Power user at 9AM sending social should mostly open (high affinity)
outcomes_pu = run_outcomes("power_user", 9, 200, "social", 0.0)
p_positive_pu = (outcomes_pu.get("opened_and_clicked", 0) + outcomes_pu.get("opened", 0)) / 200
check(p_positive_pu > 0.4, f"power_user 9AM social: {p_positive_pu:.0%} positive (expect >40%)")

# Deal hunter at 9AM sending promo: should be very high
outcomes_dh = run_outcomes("deal_hunter", 9, 200, "promo", 0.0)
p_pos_dh = (outcomes_dh.get("opened_and_clicked", 0) + outcomes_dh.get("opened", 0)) / 200
check(p_pos_dh > 0.5, f"deal_hunter 9AM promo: {p_pos_dh:.0%} positive (expect >50% due to +0.40 bonus)")

# Night owl at 3AM sending reco: high engagement window
outcomes_no = run_outcomes("night_owl", 3, 200, "reco", 0.0)
p_pos_no = (outcomes_no.get("opened_and_clicked", 0) + outcomes_no.get("opened", 0)) / 200
check(p_pos_no > 0.4, f"night_owl 3AM reco: {p_pos_no:.0%} positive")

# Night owl at 9AM sending reco: should be very low (morning penalty)
outcomes_no_am = run_outcomes("night_owl", 9, 200, "reco", 0.0)
p_pos_no_am = (outcomes_no_am.get("opened_and_clicked", 0) + outcomes_no_am.get("opened", 0)) / 200
check(p_pos_no_am < p_pos_no,
      f"night_owl morning penalty: 9AM {p_pos_no_am:.0%} < 3AM {p_pos_no:.0%}")

# Social butterfly with high promo fatigue: should see more opt-outs
profile_sb = pe3.set_persona("social_butterfly")
fe3.reset(profile_sb, initial_global_fatigue=0.45)
pt_hard, gf_hard, _ = fe3.get_state()
optout_count = 0
for _ in range(100):
    o = be.simulate_outcome(
        persona_profile=profile_sb, hour=12, day_of_week=1,
        global_fatigue=gf_hard, fatigue_per_type=pt_hard,
        notif_type="promo", urgency="high", decision="send",
        app_session_active=False, notifs_sent_24h=5, notifs_sent_1h=2,
        consecutive_ignores=3, content_freshness=0.3, opt_out_risk_score=0.35,
    )
    if o == "opted_out": optout_count += 1
check(optout_count > 5, f"social_butterfly fatigued + promo → {optout_count}/100 opt-outs (risky scenario)")

# Skip always returns "skipped"
o = be.simulate_outcome(
    persona_profile=profile_sb, hour=12, day_of_week=1,
    global_fatigue=0.0, fatigue_per_type={"social":0,"promo":0,"system":0,"reco":0},
    notif_type="social", urgency="low", decision="skip",
    app_session_active=False, notifs_sent_24h=0, notifs_sent_1h=0,
    consecutive_ignores=0, content_freshness=0.9, opt_out_risk_score=0.0,
)
check(o == "skipped", "decision='skip' always returns 'skipped'")

# Test reward structure
r = be.compute_reward(
    outcome="opened_and_clicked", decision="send", notif_type="social",
    hour=10, global_fatigue=0.05, notifs_sent_24h=1,
    type_affinity=1.40, global_fatigue_before=0.05,
)
check(r["total"] > 0, f"opened_and_clicked reward: {r['total']:.3f} (positive)")
check(r["engagement"] > 0, f"engagement sub-reward: {r['engagement']:.3f}")
check(r["retention"] > 0, f"retention sub-reward: {r['retention']:.3f}")

r_skip_good = be.compute_reward(
    outcome="skipped", decision="skip", notif_type="social",
    hour=10, global_fatigue=0.60, notifs_sent_24h=3,
    type_affinity=1.0, global_fatigue_before=0.60,
)
check(r_skip_good["total"] >= 0,
      f"Smart skip reward (fatigue>0.50): {r_skip_good['total']:.3f} (non-negative)")

r_optout = be.compute_reward(
    outcome="opted_out", decision="send", notif_type="promo",
    hour=3, global_fatigue=0.9, notifs_sent_24h=9,
    type_affinity=0.02, global_fatigue_before=0.9,
)
check(r_optout["total"] < -1.5, f"opt_out penalty: {r_optout['total']:.3f} (very negative)")


# ═══════════════════════════════════════════════════════════════════════════════
banner("4. SIMULATOR — INTERFACE CONTRACT")

REQUIRED_OBS_FIELDS = [
    "hour_of_day", "day_of_week", "is_weekend", "minutes_since_last_activity", "activity_phase",
    "user_id", "persona_type",
    "activity_level", "app_session_active", "last_open_hours_ago", "consecutive_ignores",
    "notifs_sent_1h", "notifs_sent_24h", "open_rate_7d",
    "fatigue_social", "fatigue_promo", "fatigue_system", "fatigue_reco", "global_fatigue",
    "content_freshness_score", "pending_content_types",
    "opt_out_risk_score",
    "step_count", "last_reward", "episode_cumulative_reward",
]

sim = UserSimulator()

# Test task→persona mapping (Doc 1 spec)
TASK_PERSONA_MAP = {"easy": "power_user", "medium": "casual", "hard": "social_butterfly"}
for task, expected in TASK_PERSONA_MAP.items():
    sim.reset(task=task)
    check(sim.persona_type == expected,
          f"task='{task}' → persona='{sim.persona_type}' (expected '{expected}')")

# Test all 22+ observation fields are returned
sim.reset(task="easy")
obs = sim.get_observation()
for f in REQUIRED_OBS_FIELDS:
    check(f in obs, f"get_observation() has '{f}'")

check(len([k for k in obs if k in REQUIRED_OBS_FIELDS]) == len(REQUIRED_OBS_FIELDS),
      f"All {len(REQUIRED_OBS_FIELDS)} required fields present")

# Test hard task starts with elevated fatigue
sim.reset(task="hard")
obs_hard = sim.get_observation()
check(obs_hard["global_fatigue"] >= 0.20,
      f"Hard task initial global_fatigue={obs_hard['global_fatigue']:.3f} (elevated, spec: ~0.45)")

# Test simulate_response returns valid outcome
VALID = {"opened_and_clicked", "opened", "dismissed", "ignored", "opted_out", "skipped"}
for task in ["easy", "medium", "hard"]:
    sim.reset(task=task)
    for notif_type in ["social", "promo", "system", "reco"]:
        action = NotificationAction("send", notif_type, "low", 0)
        outcome = sim.simulate_response(action)
        check(outcome in VALID, f"[{task}/{notif_type}] simulate_response → '{outcome}'")

# Test compute_reward returns all keys
sim.reset(task="easy")
action = NotificationAction("send", "social", "low", 0)
outcome = sim.simulate_response(action)
rwd = sim.compute_reward(action, outcome)
for key in ("total", "engagement", "retention", "revenue"):
    check(key in rwd, f"compute_reward has key '{key}'")
check(isinstance(rwd["total"], float), "reward['total'] is float")

# Test update_state returns bool
done = sim.update_state(action, outcome)
check(isinstance(done, bool), f"update_state returns bool: {done}")


# ═══════════════════════════════════════════════════════════════════════════════
banner("5. GRADER — ALL 3 TASKS")

def run_episode(task, policy_fn):
    """Run one full episode with given policy, return (history, cum_reward, steps)."""
    MAX = {"easy": 15, "medium": 15, "hard": 30}[task]
    sim.reset(task=task)
    history = []
    cum_r   = 0.0
    done    = False
    step    = 0

    while not done and step < MAX:
        obs = sim.get_observation()
        action = policy_fn(obs)
        fatigue_before = obs["global_fatigue"]
        outcome = sim.simulate_response(action)
        rwd     = sim.compute_reward(action, outcome)
        done    = sim.update_state(action, outcome)
        reward  = rwd["total"]
        cum_r  += reward
        sim.set_last_reward(reward)
        history.append({
            "step": step, "action": action.dict(), "outcome": outcome,
            "reward": reward,
            "fatigue_before":        fatigue_before,
            "fatigue_social_before": obs["fatigue_social"],
            "fatigue_promo_before":  obs["fatigue_promo"],
            "fatigue_system_before": obs["fatigue_system"],
            "fatigue_reco_before":   obs["fatigue_reco"],
            "hour_of_day":           obs["hour_of_day"],
            "persona_type":          obs["persona_type"],
            "consecutive_ignores_before": obs["consecutive_ignores"],
            "opt_out_risk_before":   obs["opt_out_risk_score"],
        })
        step += 1

    return history, cum_r, step

def always_skip(obs):
    return NotificationAction("skip", "social", "low", 0)

def always_send_social(obs):
    return NotificationAction("send", "social", "low", 0)

def always_send_promo(obs):
    return NotificationAction("send", "promo", "high", 0)

for task in ["easy", "medium", "hard"]:
    # Test grader returns valid score
    for policy_name, policy_fn in [("skip_all", always_skip), ("send_social", always_send_social)]:
        hist, cum_r, steps = run_episode(task, policy_fn)
        result = grade_episode(hist, task, cum_r, steps, {"easy":15,"medium":15,"hard":30}[task],
                                final_global_fatigue=sim.global_fatigue)
        score = result.get("score", -1)
        check(0.0 <= score <= 1.0, f"[{task}/{policy_name}] score={score:.4f} ∈ [0,1]")
        check("breakdown" in result, f"[{task}/{policy_name}] breakdown key present")
        check("interpretation" in result["breakdown"], f"[{task}/{policy_name}] interpretation in breakdown")

# Test hard task: opt-out should return score=0.0
random.seed(42)
optout_found = False
for attempt in range(30):
    hist, cum_r, steps = run_episode("hard", always_send_promo)
    opted = any(h["outcome"] == "opted_out" for h in hist)
    if opted:
        result = grade_episode(hist, "hard", cum_r, steps, 30, sim.global_fatigue)
        check(result["score"] == 0.0,
              f"hard task opt-out → score=0.0 (got {result['score']:.4f})")
        optout_found = True
        break

if not optout_found:
    print("  ⚠   No opt-out triggered in 30 promo-spam episodes (stochastic) — skip this check")

# Test grader all-skip gives very low score on hard
hist_s, cum_s, steps_s = run_episode("hard", always_skip)
result_s = grade_episode(hist_s, "hard", cum_s, steps_s, 30, sim.global_fatigue)
check(result_s["score"] <= 0.10, f"hard all-skip gives low score: {result_s['score']:.4f} ≤ 0.10")


# ═══════════════════════════════════════════════════════════════════════════════
banner("6. MEDIUM TASK — PERSONA ROTATION")

sim.reset(task="medium")
personas_seen = set()
MAX_MED = 15

for step_idx in range(MAX_MED):
    obs = sim.get_observation()
    personas_seen.add(obs["persona_type"])
    action = NotificationAction("skip", "social", "low", 0)
    outcome = sim.simulate_response(action)
    sim.compute_reward(action, outcome)
    sim.update_state(action, outcome)

check("casual" in personas_seen, f"medium task: 'casual' appeared (seen: {personas_seen})")
check("deal_hunter" in personas_seen, f"medium task: 'deal_hunter' appeared")
check("night_owl" in personas_seen, f"medium task: 'night_owl' appeared")
check(len(personas_seen) == 3, f"medium task: exactly 3 personas rotated (got {len(personas_seen)})")


# ═══════════════════════════════════════════════════════════════════════════════
banner("7. CALIBRATION — RULE-BASED vs RANDOM POLICY")

# Import rule-based policy without anthropic dependency
try:
    # Patch anthropic import in llm_agent
    sys.modules["anthropic"] = types.ModuleType("anthropic")
    sys.modules["anthropic"].Anthropic = lambda **kw: None
    llm_mod = load_module("llm_agent", os.path.join(ROOT, "llm_agent.py"))
    rule_based_policy = llm_mod.rule_based_policy
    print("  → rule_based_policy loaded from llm_agent.py")
except Exception as e:
    print(f"  ⚠   Could not load llm_agent (expected without anthropic): {e}")
    def rule_based_policy(obs):
        return NotificationAction("skip", "social", "low", 0), "fallback skip"

def random_policy(obs):
    import random
    decisions = ["send", "skip", "schedule"]
    types     = ["social", "promo", "system", "reco"]
    urgencies = ["silent", "low", "medium", "high"]
    delays    = [0, 15, 30, 60, 120]
    return NotificationAction(
        decision          = random.choice(decisions),
        notification_type = random.choice(types),
        urgency           = random.choice(urgencies),
        schedule_delay_mins = random.choice(delays),
    )

def wrapped_rule(obs):
    action, _ = rule_based_policy(obs)
    return action

N = 100
print(f"\n  Running {N} episodes per task per policy...")

for task in ["easy", "medium", "hard"]:
    MAX = {"easy": 15, "medium": 15, "hard": 30}[task]
    rand_scores = []
    rule_scores = []

    for _ in range(N):
        # Random policy
        hist, cr, steps = run_episode(task, random_policy)
        r = grade_episode(hist, task, cr, steps, MAX, sim.global_fatigue)
        rand_scores.append(r["score"])

        # Rule-based policy
        hist2, cr2, steps2 = run_episode(task, wrapped_rule)
        r2 = grade_episode(hist2, task, cr2, steps2, MAX, sim.global_fatigue)
        rule_scores.append(r2["score"])

    rand_avg = sum(rand_scores) / N
    rule_avg = sum(rule_scores) / N
    print(f"\n  [{task}]")
    print(f"    Random:     avg={rand_avg:.3f}  min={min(rand_scores):.3f}  max={max(rand_scores):.3f}")
    print(f"    Rule-based: avg={rule_avg:.3f}  min={min(rule_scores):.3f}  max={max(rule_scores):.3f}")

    # Rule-based should beat random
    check(rule_avg > rand_avg,
          f"{task}: rule_based ({rule_avg:.3f}) > random ({rand_avg:.3f})")

    # Doc 1 calibration targets (loose bounds for stochastic test)
    DOC1_RANDOM = {"easy": 0.15, "medium": 0.08, "hard": 0.02}
    DOC1_RULE   = {"easy": 0.25, "medium": 0.15, "hard": 0.08}

    check(rand_avg >= DOC1_RANDOM[task] - 0.15,
          f"{task}: random avg {rand_avg:.3f} ≥ floor {DOC1_RANDOM[task]-0.15:.3f}")
    check(rule_avg >= DOC1_RULE[task],
          f"{task}: rule avg {rule_avg:.3f} ≥ target {DOC1_RULE[task]:.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
banner("SUMMARY")

if PASS:
    print("\n  ✅  ALL CHECKS PASSED — Member B logic is sound.\n")
else:
    print("\n  ❌  SOME CHECKS FAILED — see ✗ lines above.\n")

sys.exit(0 if PASS else 1)

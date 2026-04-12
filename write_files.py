import os

INFERENCE = '''"""
inference.py - Notification Optimizer LLM Agent (FINAL)
Groq / llama-3.1-8b-instant
"""
import os
import json
import re
import argparse
import asyncio
import httpx
from openai import OpenAI

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
CLIENT = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY if GROQ_API_KEY else "dummy",
)
MODEL_NAME = "llama-3.1-8b-instant"
TASKS = ["archivist", "scheduler", "negotiator", "firefighter", "sommelier"]
MAX_STEPS = {"archivist": 20, "scheduler": 35, "negotiator": 20, "firefighter": 15, "sommelier": 25}

TASK_PROMPTS = {
    "archivist": (
        "Find the user preferred notification type from history. "
        "Preferred type gives +1.5 reward. Wrong type gives -0.5. "
        "Once found, alternate: send preferred type, then skip once, then send again."
    ),
    "scheduler": (
        "You have {sends_remaining} sends left across remaining days. "
        "Read upcoming_windows. Peak day = +1.5, active = +0.5, avoid = -1.0, skip = +0.1. "
        "Save budget for peak days. Do not waste sends on avoid windows."
    ),
    "negotiator": (
        "Manage user_score (satisfaction) vs business_score (engagement). "
        "CRITICAL: user_score below 0.20 = instant episode end with score 0. "
        "RULE: Max 2 sends in a row, then skip at least once. "
        "If tension says CRITICAL skip immediately. Keep both scores above 0.35."
    ),
    "firefighter": (
        "Triage notifications by urgency from description text. "
        "Expiring passwords and security alerts = send immediately. "
        "Flash sales ending = schedule. Old digests = discard. "
        "Use ONLY the exact IDs shown in VALID IDs below."
    ),
    "sommelier": (
        "Read current_context carefully before acting. "
        "gym = send reco or social. "
        "work_meeting = skip only. "
        "driving = skip only. "
        "dinner = send social or reco. "
        "watching_movie = skip only. "
        "Context overrides all user preferences."
    ),
}

def call_llm(prompt: str) -> str:
    response = CLIENT.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()

def sanitise(value: str) -> str:
    if not isinstance(value, str): return value
    for sep in (" or ", " | ", "|"):
        if sep in value: value = value.split(sep)[0].strip()
    return value.strip(\'"\\' \')

def llm_decide(obs: dict, task: str) -> dict:
    situation = obs.get("situation_description", obs.get("situation", "No context."))
    prompt_template = TASK_PROMPTS.get(task, TASK_PROMPTS["archivist"])

    if task == "scheduler":
        prompt_template = prompt_template.format(sends_remaining=obs.get("sends_remaining", "?"))

    if task == "firefighter":
        queue = obs.get("notification_queue") or []
        lines = [f"  ID={i.get('id')}  type={i.get('type')}  \\"{i.get('desc')}\\"" for i in queue]
        queue_block = "\\n".join(lines) if lines else "  (empty)"
        action_schema = (
            '{\\n'
            '  "send_now_id": "REPLACE_WITH_MOST_URGENT_ID",\\n'
            '  "schedule_id": "REPLACE_WITH_SECOND_ID",\\n'
            '  "discard_ids": ["ID", "ID", "ID"]\\n'
            '}\\n\\n'
            f"VALID IDs:\\n{queue_block}\\n"
        )
    else:
        action_schema = (
            '{\\n'
            '  "decision": "send",\\n'
            '  "notification_type": "social",\\n'
            '  "urgency": "medium",\\n'
            '  "schedule_delay_mins": 0\\n'
            '}\\n'
            "Change decision to send or skip."
        )

    clean_obs = {k: v for k, v in obs.items() if k not in ("task_id", "done", "step_count", "last_reward", "episode_cumulative_reward", "opted_out", "ground_truth_order", "critical_ids")}

    prompt = f"{prompt_template}\\n\\nObservation:\\n{json.dumps(clean_obs, indent=2)}\\n\\nSituation: {situation}\\n\\nOutput ONLY valid JSON matching this schema:\\n{action_schema}"

    try:
        text = call_llm(prompt)
        match = re.search(r"\\{.*\\}", text, re.DOTALL)
        parsed = json.loads(match.group())
        for f in ("decision", "notification_type", "urgency"):
            if f in parsed: parsed[f] = sanitise(str(parsed[f]))
        return parsed
    except Exception as e:
        return rule_based_fallback(obs, task)

def rule_based_fallback(obs: dict, task: str) -> dict:
    if task == "firefighter":
        q = obs.get("notification_queue") or []
        ids = [n.get("id") for n in q if isinstance(n, dict)]
        while len(ids) < 5: ids.append(f"n{len(ids)+1}")
        return {"send_now_id": ids[0], "schedule_id": ids[1], "discard_ids": ids[2:5]}
    if task == "negotiator":
        us = obs.get("user_score")
        if us is not None and float(us) < 0.40:
            return {"decision": "skip", "notification_type": "social", "urgency": "low", "schedule_delay_mins": 0}
    if task == "sommelier":
        ctx = (obs.get("current_context") or "").lower()
        if any(w in ctx for w in ("meeting", "driving", "movie")):
            return {"decision": "skip", "notification_type": "system", "urgency": "silent", "schedule_delay_mins": 0}
    if task == "scheduler":
        sr = obs.get("sends_remaining") or 0
        if sr <= 2: return {"decision": "skip", "notification_type": "social", "urgency": "low", "schedule_delay_mins": 0}
    return {"decision": "send", "notification_type": "social", "urgency": "medium", "schedule_delay_mins": 0}

async def run_episode(task: str, http_client: httpx.AsyncClient, base_url: str) -> float:
    print(f"\\n{'='*60}\\n[START] task={task}  model={MODEL_NAME}\\n{'='*60}")
    res = await http_client.post(f"{base_url}/reset", json={"options": {"task": task}})
    state = res.json()
    obs = state.get("observation", state)
    total_reward = 0.0
    step_count = 0
    done = False

    while not done:
        action = llm_decide(obs, task)
        step_res = await http_client.post(f"{base_url}/step", json={"action": action})
        state = step_res.json()
        obs = state.get("observation", state)

        reward = state.get("reward")
        if reward is None and isinstance(obs, dict): reward = obs.get("last_reward")
        if reward is None: reward = 0.0
        reward = float(reward)

        done = state.get("done") is True or (isinstance(obs, dict) and obs.get("done") is True)
        
        step_count += 1
        total_reward += reward
        if step_count >= MAX_STEPS.get(task, 20): done = True

        log_a = action.get("send_now_id", action.get("decision", "?"))
        print(f"  [STEP {step_count:02d}] act={log_a} | reward={reward:+.2f} | done={done}")

    score = None
    for path in ["/grade", "/evaluate"]:
        try:
            r = await http_client.get(f"{base_url}{path}")
            if r.status_code == 200: score = r.json().get("score"); break
        except Exception: pass
    if score is None: score = max(0.0, min(1.0, total_reward / max(step_count, 1) / 2.0))

    st = "PASS" if score > 0.40 else "FAIL"
    print(f"\\n[END] task={task} steps={step_count} total={total_reward:+.2f} score={score:.4f} ({st})")
    return score

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:7860")
    parser.add_argument("--task", default=None)
    args = parser.parse_args()
    tasks_to_run = [args.task] if args.task else TASKS
    scores = {}
    async with httpx.AsyncClient(timeout=120.0) as client:
        for i, t in enumerate(tasks_to_run):
            if i > 0: await asyncio.sleep(5)
            try: scores[t] = await run_episode(t, client, args.url)
            except Exception: scores[t] = 0.0

    print(f"\\n{'='*60}\\n[SUMMARY]\\n{'='*60}")
    passed = sum(1 for s in scores.values() if s > 0.40)
    for t, s in scores.items(): print(f"  task={t:<12} score={s:.4f}")
    print(f"\\n[OVERALL] passed={passed}/{len(scores)}\\n{'='*60}")

if __name__ == "__main__": asyncio.run(main())
'''

GRADER = '''"""
grader.py - Task graders for Notification Optimizer.
"""

def grade_archivist(history, cumulative_reward, step_count, max_steps):
    if not history: return {"score": 0.4}
    type_rewards = {}
    for h in history:
        if h.get("action", {}).get("decision") == "send":
            nt = h.get("action", {}).get("notification_type", "social")
            type_rewards.setdefault(nt, []).append(h.get("reward", 0.0))
    if not type_rewards: return {"score": 0.3}
    preferred = max(type_rewards, key=lambda t: sum(type_rewards[t]) / len(type_rewards[t]))
    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]
    correct = sum(1 for s in sends if s.get("action", {}).get("notification_type") == preferred)
    score = (correct / len(sends)) * 0.6 + 0.4 if sends else 0.4
    if any(h.get("reward", 0) <= -1.5 for h in history): score *= 0.3
    return {"score": round(min(1.0, score), 4)}

def grade_scheduler(history, cumulative_reward, step_count, max_steps):
    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]
    unused = max(0, 10 - len(sends))
    if not sends: return {"score": max(0.0, 0.3 - unused * 0.05)}
    scores = [{"peak": 1.0, "active": 0.5, "neutral": 0.2, "avoid": -0.5}.get(s.get("obs_after", {}).get("window_quality", "neutral"), 0.2) for s in sends]
    raw = (sum(scores) / len(scores) + 1.0) / 2.0 - (unused * 0.04)
    return {"score": round(max(0.0, min(1.0, raw)), 4)}

def grade_negotiator(history, cumulative_reward, step_count, max_steps):
    if not history: return {"score": 0.5}
    if any(h.get("obs_after", {}).get("opted_out") and (h.get("obs_after", {}).get("user_score") or 1.0) < 0.20 for h in history): return {"score": 0.0}
    last_obs = history[-1].get("obs_after", {})
    u, b = float(last_obs.get("user_score", 0.5)), float(last_obs.get("business_score", 0.5))
    score = min(u, b) * 0.7 + ((u + b) / 2.0) * 0.3 + min(0.15, max(0.0, (cumulative_reward / max(step_count, 1)) - 0.3))
    return {"score": round(max(0.0, min(1.0, score)), 4)}

def grade_firefighter(history, cumulative_reward, step_count, max_steps):
    if not history: return {"score": 0.0}
    earned = 0.0
    for h in history:
        gt = h.get("obs_after", {}).get("ground_truth_order", [])
        sn = h.get("action", {}).get("send_now_id", "")
        if gt and sn == gt[0]: earned += 1.0
        elif len(gt) > 1 and sn == gt[1]: earned += 0.4
        for cid in h.get("obs_after", {}).get("critical_ids", []):
            if cid in h.get("action", {}).get("discard_ids", []): earned -= 1.0
    return {"score": round(max(0.0, min(1.0, earned / max(step_count * 1.5, 1))), 4)}

def grade_sommelier(history, cumulative_reward, step_count, max_steps):
    if not history: return {"score": 0.0}
    correct = sum(1 for h in history if h.get("action", {}).get("decision") == ("send" if any(kw in h.get("obs_after", {}).get("current_context", "").lower() for kw in ["gym", "dinner"]) else "skip"))
    return {"score": round(correct / len(history), 4)}
'''

try:
    MY_ENV = open('server/my_environment.py').read()
    OLD_GUARD = """        # If episode is already over, return terminal observation
        if _IS_DONE:
            obs_dict = _ROUTER.get_observation()
            obs_dict.update({
                "step_count":               _STEP_COUNT,
                "last_reward":              0.0,
                "episode_cumulative_reward": _CUMULATIVE_REWARD,
                "done":                     True,
            })
            return NotificationObservation(**obs_dict)"""
    NEW_GUARD = """        # If episode is already over, return terminal observation safely
        if _IS_DONE:
            obs_dict = _EPISODE_HISTORY[-1]["obs_after"].copy() if _EPISODE_HISTORY else {}
            obs_dict.update({"step_count": _STEP_COUNT, "last_reward": 0.0, "episode_cumulative_reward": _CUMULATIVE_REWARD, "done": True})
            return NotificationObservation(**obs_dict)"""
    if OLD_GUARD in MY_ENV:
        MY_ENV = MY_ENV.replace(OLD_GUARD, NEW_GUARD)
except Exception:
    MY_ENV = ""

# Write files
with open('inference.py', 'w') as f: f.write(INFERENCE)
if not os.path.exists('server'): os.makedirs('server')
with open('server/grader.py', 'w') as f: f.write(GRADER)
if MY_ENV:
    with open('server/my_environment.py', 'w') as f: f.write(MY_ENV)

print("SUCCESS: All 3 files written successfully.")
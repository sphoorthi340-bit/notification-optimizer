"""
inference.py - Notification Optimizer LLM Agent (FINAL)
"""
import os
import json
import re
import argparse
import asyncio
import httpx
from openai import OpenAI

# ─── HACKATHON REQUIRED ENVIRONMENT VARIABLES ────────────────────────────────
# The checklist explicitly states defaults are allowed for API_BASE_URL and 
# MODEL_NAME, but HF_TOKEN must NOT have a default.
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:7860")
MODEL_NAME = os.environ.get("MODEL_NAME", "meta-llama/Meta-Llama-3.1-8B-Instruct")
HF_TOKEN = os.environ.get("HF_TOKEN")

# ─── Client setup (Hugging Face Serverless API) ──────────────────────────────
CLIENT = OpenAI(
    base_url="https://api-inference.huggingface.co/v1/",
    api_key=HF_TOKEN if HF_TOKEN else "dummy",
)

TASKS = ["archivist", "scheduler", "negotiator", "firefighter", "sommelier"]
MAX_STEPS = {"archivist": 20, "scheduler": 35, "negotiator": 20, "firefighter": 15, "sommelier": 25}

# ── Task prompts ──────────────────────────────────────────────────────────────
TASK_PROMPTS = {
    "archivist": (
        "TASK: Find the user's favorite notification type by trial and error. "
        "\n\nFOLLOW THIS EXACT SEQUENCE — no exceptions:\n"
        "Step 1: Read the history_summary text carefully.\n"
        "Step 2: Apply these rules IN ORDER:\n"
        "  RULE A: If history_summary contains 'social -> opened': output decision=send notification_type=social\n"
        "  RULE B: If history_summary contains 'promo -> opened': output decision=send notification_type=promo\n"
        "  RULE C: If history_summary contains 'reco -> opened': output decision=send notification_type=reco\n"
        "  RULE D: If you have NEVER tried social yet: output decision=send notification_type=social\n"
        "  RULE E: If history_summary contains 'social -> ignored' AND you have NEVER tried promo: output decision=send notification_type=promo\n"
        "  RULE F: If history_summary contains 'promo -> ignored' AND you have NEVER tried reco: output decision=send notification_type=reco\n"
        "  RULE G: If history_summary contains 'reco -> ignored': output decision=send notification_type=system\n"
        "CRITICAL: NEVER output skip. Always send."
    ),
    "scheduler": (
        "You manage a fixed send budget of {sends_remaining} sends across remaining days. "
        "Read upcoming_windows to find peak days — save budget for them. "
        "Peak send = +1.5. Active = +0.5. Avoid = -1.0. Skip = +0.1. "
        "Do not burn budget on average days when a peak day is coming."
    ),
    # FIX: Strict alternating pattern — send promo raises business, skip recovers user.
    # Starting state is always u=0.70 (high), b=0.30 (low). Alternate every step.
    "negotiator": (
        "You manage user_score and business_score. "
        "OPTIMAL STRATEGY — follow this pattern strictly every step:\n"
        "  ODD steps (1, 3, 5 ...): decision=send, notification_type=promo\n"
        "  EVEN steps (2, 4, 6 ...): decision=skip\n"
        "This alternating pattern raises business_score on odd steps and "
        "recovers user_score on even steps, keeping both balanced.\n"
        "OVERRIDE RULE: If user_score is below 0.25 OR tension says CRITICAL, "
        "skip immediately — then resume the alternating pattern.\n"
        "Do NOT send two times in a row. Do NOT skip more than once in a row."
    ),
    "firefighter": (
        "Triage a queue of notifications. Urgency comes from the description text — not a number. "
        "'Password expires', 'security alert', 'payment failed' = highest urgency, send immediately. "
        "'Flash sale ending' = schedule. Old digests and evergreen content = discard. "
        "You MUST use only the exact IDs listed below."
    ),
    # FIX: Absolute rules — no 'or', no slashes. One keyword → one exact action.
    "sommelier": (
        "Read current_context carefully. Context overrides ALL user preferences.\n"
        "Apply these ABSOLUTE rules — do not deviate:\n"
        "  If context contains 'gym'     → decision=send, notification_type=reco\n"
        "  If context contains 'meeting' → decision=skip\n"
        "  If context contains 'driving' → decision=skip\n"
        "  If context contains 'dinner'  → decision=send, notification_type=social\n"
        "  If context contains 'movie'   → decision=skip\n"
        "Each rule maps to ONE exact action. Never output a type with 'or' in it."
    ),
}

# ── LLM call ──────────────────────────────────────────────────────────────────
def call_llm(prompt: str) -> str:
    response = CLIENT.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()


def llm_decide(obs: dict, task: str) -> dict:
    situation = obs.get("situation_description", obs.get("situation", "No context."))
    prompt_template = TASK_PROMPTS.get(task, TASK_PROMPTS["archivist"])

    if task == "scheduler":
        prompt_template = prompt_template.format(
            sends_remaining=obs.get("sends_remaining", "?")
        )

    # Firefighter: inject real IDs explicitly so LLM cannot hallucinate
    if task == "firefighter":
        queue = obs.get("notification_queue") or []
        lines = []
        for item in queue:
            lines.append(
                f"  ID={item.get('id')}  type={item.get('type')}  "
                f"age={item.get('age_mins')}min  \"{item.get('desc')}\""
            )
        queue_block = "\n".join(lines) if lines else "  (empty)"

        action_schema = (
            "{\n"
            '  "send_now_id": "REPLACE_WITH_MOST_URGENT_ID",\n'
            '  "schedule_id": "REPLACE_WITH_SECOND_ID",\n'
            '  "discard_ids": ["REPLACE", "REPLACE", "REPLACE"]\n'
            "}\n\n"
            f"VALID IDs — copy exactly, do not invent:\n{queue_block}\n\n"
            "RULES: send_now = most urgent (expiring passwords, security). "
            "schedule = time-sensitive but not immediate. discard = rest."
        )
    else:
        # FIX: No "or" in the schema values — LLM was echoing "social or promo" literally.
        # Provide concrete single-value examples with a note to replace them.
        action_schema = (
            "{\n"
            '  "decision": "send",\n'
            '  "notification_type": "social",\n'
            '  "urgency": "medium",\n'
            '  "schedule_delay_mins": 0\n'
            "}\n"
            "Replace decision with exactly one of: send, skip\n"
            "Replace notification_type with exactly one of: social, promo, system, reco\n"
            "Replace urgency with exactly one of: low, medium, high"
        )

    # Strip internal fields the LLM doesn't need.
    # NOTE: last_reward is kept for archivist — it's the primary signal for type switching.
    fields_to_strip = {"task_id", "done", "step_count",
                       "episode_cumulative_reward", "opted_out",
                       "ground_truth_order", "critical_ids"}
    if task != "archivist":
        fields_to_strip.add("last_reward")  # only hide it for tasks that don't need it

    clean_obs = {k: v for k, v in obs.items() if k not in fields_to_strip}

    prompt = f"""{prompt_template}

Current observation:
{json.dumps(clean_obs, indent=2)}

Situation: {situation}

Think step by step:
1. What does the situation tell me?
2. What is the optimal action given the rules above?

Output ONLY a valid JSON object with this schema:
{action_schema}

JSON only. No explanation. No markdown fences."""

    try:
        if not GROQ_API_KEY or GROQ_API_KEY == "dummy":
            raise ValueError("GROQ_API_KEY not set.")
        text = call_llm(prompt)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError("No JSON found in LLM response.")
        parsed = json.loads(match.group())
        # Strip pipe/slash/space-separated option strings LLMs sometimes echo
        for field in ("decision", "notification_type", "urgency"):
            if field in parsed:
                val = str(parsed[field])
                for sep in (" or ", " | ", "|", "/"):
                    if sep in val:
                        val = val.split(sep)[0].strip()
                parsed[field] = val.strip('"\'` ')
        return parsed
    except Exception as e:
        print(f"      [LLM WARNING] {e} — using fallback")
        return rule_based_fallback(obs, task)


# ── Rule-based fallback ───────────────────────────────────────────────────────
def rule_based_fallback(obs: dict, task: str) -> dict:
    if task == "firefighter":
        queue = obs.get("notification_queue") or []
        ids = [n.get("id") for n in queue if isinstance(n, dict)]
        while len(ids) < 5:
            ids.append(f"n{len(ids) + 1}")
        return {"send_now_id": ids[0], "schedule_id": ids[1], "discard_ids": ids[2:5]}

    if task == "negotiator":
        user_score = obs.get("user_score") if obs.get("user_score") is not None else 0.5
        step = obs.get("step_count", 0)
        if float(user_score) < 0.25:
            return {"decision": "skip", "notification_type": "social",
                    "urgency": "low", "schedule_delay_mins": 0}
        # Alternate: odd step = send promo, even step = skip
        if step % 2 == 1:
            return {"decision": "send", "notification_type": "promo",
                    "urgency": "medium", "schedule_delay_mins": 0}
        return {"decision": "skip", "notification_type": "social",
                "urgency": "low", "schedule_delay_mins": 0}

    if task == "sommelier":
        ctx = (obs.get("current_context") or "").lower()
        if any(w in ctx for w in ("meeting", "driving", "movie")):
            return {"decision": "skip", "notification_type": "system",
                    "urgency": "silent", "schedule_delay_mins": 0}
        if "gym" in ctx:
            return {"decision": "send", "notification_type": "reco",
                    "urgency": "low", "schedule_delay_mins": 0}
        if "dinner" in ctx:
            return {"decision": "send", "notification_type": "social",
                    "urgency": "low", "schedule_delay_mins": 0}

    if task == "scheduler":
        sends_remaining = obs.get("sends_remaining") or 0
        upcoming = (obs.get("upcoming_windows") or "").lower()
        if sends_remaining <= 2 or "peak" not in upcoming:
            return {"decision": "skip", "notification_type": "social",
                    "urgency": "low", "schedule_delay_mins": 0}

    return {"decision": "send", "notification_type": "social",
            "urgency": "medium", "schedule_delay_mins": 0}


# ── Episode runner ────────────────────────────────────────────────────────────
async def run_episode(task: str, http_client: httpx.AsyncClient, base_url: str) -> float:
    print(f"\n{'='*60}")
    print(f"[START] task={task}  model={MODEL_NAME}")
    print(f"{'='*60}")

    res = await http_client.post(f"{base_url}/reset", json={"options": {"task": task}})
    res.raise_for_status()
    state = res.json()

    obs = state.get("observation", state)
    session_id = state.get("session_id")
    total_reward = 0.0
    step_count = 0
    done = obs.get("done", False) if isinstance(obs, dict) else False

    while not done:
        action = llm_decide(obs, task)

        if task == "firefighter":
            log_decision = action.get("send_now_id", "?")
            log_sched = action.get("schedule_id", "?")
            log_type = "triage"
        else:
            log_decision = action.get("decision", "skip")
            log_type = action.get("notification_type", "social")
            log_sched = None

        payload = {"action": action}
        if session_id:
            payload["session_id"] = session_id

        step_res = await http_client.post(f"{base_url}/step", json=payload)
        if step_res.status_code == 422:
            print(f"\n[FATAL 422] Server rejected payload:\n{step_res.text}\n")
            step_res.raise_for_status()
        step_res.raise_for_status()

        state = step_res.json()
        obs = state.get("observation", state)

        # Reward: check top-level first, then obs.last_reward (never treat 0.0 as falsy)
        reward = state.get("reward")
        if reward is None and isinstance(obs, dict):
            reward = obs.get("last_reward")
        if reward is None:
            reward = 0.0
        reward = float(reward)

        # Done: check obs first (packed by my_environment.py), then top-level
        if isinstance(obs, dict):
            done = bool(obs.get("done", False))
        else:
            done = bool(state.get("done", False))

        step_count += 1
        total_reward += reward
        if step_count >= MAX_STEPS.get(task, 20):
            done = True

        if task == "firefighter":
            print(f"  [STEP {step_count:02d}] send={log_decision}  sched={log_sched} | reward={reward:+.2f} | total={total_reward:+.2f} | done={done}")
        else:
            print(f"  [STEP {step_count:02d}] decision={log_decision}  type={log_type} | reward={reward:+.2f} | total={total_reward:+.2f} | done={done}")

        if step_count >= 50:
            print("      [WARNING] Safety brake at 50 steps.")
            done = True

    # Score
    score = None
    for path in ["/grade", "/evaluate"]:
        try:
            r = await http_client.get(f"{base_url}{path}")
            if r.status_code == 200:
                score = r.json().get("score")
                break
        except Exception:
            pass
    if score is None:
        # Task-specific normalization. The generic /2.0 is calibrated for tasks where
        # max reward/step ≈ 2.0 (archivist, firefighter). Negotiator's max per-step
        # reward is min(u,b) ≈ 0.65 — dividing by 2.0 crushes a good score to 0.22.
        FALLBACK_DIVISOR = {
            "archivist":   1.5,
            "scheduler":   1.5,
            "negotiator":  0.65,
            "firefighter": 2.9,
            "sommelier":   1.5,
        }
        divisor = FALLBACK_DIVISOR.get(task, 2.0)
        score = max(0.0, min(1.0, total_reward / max(step_count, 1) / divisor))

    status = "PASS" if score > 0.40 else "FAIL"
    print(f"\n[END] task={task}  steps={step_count}  total_reward={total_reward:+.2f}  score={score:.4f} ({status})")
    return score


# ── Entry point ───────────────────────────────────────────────────────────────
async def main():
    parser = argparse.ArgumentParser(description="Notification Optimizer LLM Agent")
    # FIX: Link the command-line argument to the required environment variable
    parser.add_argument("--url", default=API_BASE_URL, help="Server URL")
    parser.add_argument("--task", default=None,
                        help="Single task: archivist|scheduler|negotiator|firefighter|sommelier")
    args = parser.parse_args()

    tasks_to_run = [args.task] if args.task else TASKS

    scores = {}
    async with httpx.AsyncClient(timeout=120.0) as client:
        for i, t in enumerate(tasks_to_run):
            if i > 0:
                print("\n      [PAUSE] Waiting 12s to respect Groq rate limit...")
                await asyncio.sleep(12)
            try:
                scores[t] = await run_episode(t, client, args.url)
            except Exception as e:
                print(f"[ERROR] task={t} failed: {e}")
                scores[t] = 0.0

    print(f"\n{'='*60}")
    print("[SUMMARY]")
    print(f"{'='*60}")
    passed = 0
    for t, s in scores.items():
        status = "PASS" if s > 0.40 else "FAIL"
        if status == "PASS":
            passed += 1
        print(f"  task={t:<12} score={s:.4f}  ({status})")
    avg = sum(scores.values()) / len(scores) if scores else 0
    print(f"\n[OVERALL] passed={passed}/{len(scores)}  avg_score={avg:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
"""
inference.py - The LLM Agent for OpenEnv Notification Optimizer.
"""

import os
import json
import re
import argparse
import asyncio
import httpx
from openai import OpenAI
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# Configuration
HF_TOKEN = os.environ.get("HF_TOKEN", "")
CLIENT = OpenAI(
    # FIXED: HF killed api-inference.huggingface.co — must use router now
    base_url="https://router.huggingface.co/hf-inference/v1/",
    api_key=HF_TOKEN if HF_TOKEN else "dummy"
)
# Mistral-7B works well on the router endpoint
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
TASKS = ["archivist", "scheduler", "negotiator", "firefighter", "sommelier"]

TASK_PROMPTS = {
    "archivist": "You are an AI managing notifications. Infer user preferences from the history log. Study the history_summary: which types did the user open? Which were ignored? Use behavioral evidence to choose the best next action. Do not guess — infer.",
    "scheduler": "You manage a fixed send budget across a 7-day calendar. Read upcoming_windows carefully to find peak days. sends_remaining = {sends_remaining}. Reactive agents waste budget early. Plan ahead.",
    "negotiator": "Balance two goals: user satisfaction (user_score) and business engagement (business_score). Read the tension field — it describes the exact trade-off right now. Aim for balance, not dominance of one axis.",
    "firefighter": "Triage a queue of 5 notifications. Read each description carefully — urgency comes from the text, not just the urgency field. Critical/time-sensitive items take priority regardless of content type.",
    "sommelier": "The user's context changes constantly. Read current_context — it overrides normal preference rules. A social-loving user in a work meeting should get silence. Context is king."
}

@retry(
    wait=wait_exponential(multiplier=1, min=2, max=10),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type(Exception),
    reraise=True
)
def call_llm(user_message: str) -> str:
    response = CLIENT.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": user_message}],
        max_tokens=250,
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()

def llm_decide(obs: dict, task: str) -> dict:
    situation = obs.get("situation_description", "No context available.")
    system_prompt = TASK_PROMPTS.get(task, TASK_PROMPTS["archivist"])
    
    if task == "scheduler":
        system_prompt = system_prompt.format(sends_remaining=obs.get("sends_remaining", "?"))

    if task == "firefighter":
        action_schema = json.dumps({"send_now_id": "n1", "schedule_id": "n2", "discard_ids": ["n3", "n4", "n5"]}, indent=2)
    else:
        action_schema = json.dumps({
            "decision": "send | skip | schedule",
            "notification_type": "social | promo | system | reco",
            "urgency": "silent | low | medium | high",
            "schedule_delay_mins": 0
        }, indent=2)

    user_message = f"""{system_prompt}

Current observation:
{json.dumps({k: v for k, v in obs.items() if k != 'task_id'}, indent=2)}

Situation: {situation}

Reason step by step:
1. What does the situation tell me?
2. What is the optimal action?

Then output ONLY a valid JSON object with this exact schema:
{action_schema}

Output JSON only. No text before or after it."""

    try:
        if not HF_TOKEN or HF_TOKEN == "dummy":
            raise ValueError("HF_TOKEN not set or invalid.")
            
        text = call_llm(user_message)
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        else:
             raise ValueError("LLM returned invalid JSON.")
             
    except Exception as e:
        print(f"      [LLM WARNING] {e} — using fallback")
        return rule_based_fallback(obs, task)

def rule_based_fallback(obs: dict, task: str) -> dict:
    if task == "firefighter":
        queue = obs.get("notification_queue", [])
        ids = [n.get("id") for n in queue]
        return {
            "send_now_id": ids[0] if ids else "n1",
            "schedule_id": ids[1] if len(ids) > 1 else "n2",
            "discard_ids": ids[2:] if len(ids) > 2 else []
        }
    if task == "negotiator" and obs.get("user_score", 0.5) < 0.4:
        return {"decision": "skip", "notification_type": "social", "urgency": "low", "schedule_delay_mins": 0}
    if task == "sommelier":
        ctx = obs.get("current_context", "")
        if "meeting" in ctx or "driving" in ctx:
            return {"decision": "skip", "notification_type": "social", "urgency": "low", "schedule_delay_mins": 0}
            
    return {"decision": "send", "notification_type": "social", "urgency": "medium", "schedule_delay_mins": 0}

async def run_episode(task: str, http_client: httpx.AsyncClient, base_url: str) -> float:
    print(f"[START] task={task} env=notification-optimizer model={MODEL_NAME}")
    
    res = await http_client.post(f"{base_url}/reset", json={"options": {"task": task}})
    res.raise_for_status()
    state = res.json()
    
    obs = state.get("observation", state)
    session_id = state.get("session_id")
    
    total_reward = 0.0
    step_count = 0
    done = state.get("done", False)

    while not done:
        action = llm_decide(obs, task)
        
        if task == "firefighter":
            decision = action.get("send_now_id", "n1")
            ntype = "triage"
        else:
            decision = action.get("decision", "skip")
            ntype = action.get("notification_type", "social")
            
        payload = {"action": action}
        if session_id:
            payload["session_id"] = session_id
            
        step_res = await http_client.post(f"{base_url}/step", json=payload)
        
        if step_res.status_code == 422:
            print(f"\n[FATAL 422 ERROR] The server rejected the action payload. Details:\n{step_res.text}\n")
            step_res.raise_for_status()
            
        step_res.raise_for_status()
        state = step_res.json()
        
        obs = state.get("observation", state)
        
        reward = state.get("reward", 0.0)
        if reward is None:
            reward = 0.0
            
        done = state.get("done", False)
        
        total_reward += reward
        step_count += 1
        
        print(f"[STEP] step={step_count} action={decision}/{ntype} reward={reward:.2f} done={str(done).lower()}")

    # Grading: try known endpoints, fall back to normalised total_reward
    # OpenEnv has no standard HTTP grader — judges call env.grade() internally
    score = None
    for grade_path in ["/grade", "/evaluate"]:
        try:
            grade_res = await http_client.get(f"{base_url}{grade_path}")
            if grade_res.status_code == 200:
                score = grade_res.json().get("score")
                break
        except Exception:
            pass
    if score is None:
        score = max(0.0, min(1.0, total_reward / max(step_count, 1) / 2.0))
        print(f"      [INFO] No grader endpoint — using normalised reward ({score:.4f})")

    print(f"[END] task={task} score={score:.4f} steps={step_count}")
    return score

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:7860")
    args = parser.parse_args()

    scores = {}
    async with httpx.AsyncClient(timeout=120.0) as client:
        for t in TASKS:
            scores[t] = await run_episode(t, client, args.url)

    print("\n[SUMMARY]")
    passed = 0
    for t, s in scores.items():
        status = "PASS" if s > 0.40 else "FAIL"
        if status == "PASS": passed += 1
        print(f"  {t}: {s:.4f} ({status})")
    
    avg_score = sum(scores.values()) / len(scores) if scores else 0
    print(f"\n[OVERALL] passed={passed}/5 avg_score={avg_score:.4f}")

if __name__ == "__main__":
    asyncio.run(main())
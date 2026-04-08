import asyncio
import os
import textwrap
import json
from typing import List, Optional
from openai import OpenAI
import httpx

# Mandatory Variables
API_KEY = os.getenv("HF_TOKEN") or "dummy_key"
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK = "notification-optimizer"

# Point this at your live Space URL
ENV_API_URL = os.getenv("ENV_API_URL", "https://shanx0545-notification-optimizer.hf.space")
TASKS = ["easy", "medium", "hard", "night_shift", "deal_chaser"]

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

SYSTEM_PROMPT = textwrap.dedent("""
    You are an AI agent managing push notifications. Maximize engagement, avoid opt-outs.
    Valid Action Schema:
    {
      "decision": "send" | "skip" | "schedule",
      "notification_type": "social" | "promo" | "system" | "reco",
      "urgency": "silent" | "low" | "medium" | "high",
      "schedule_delay_mins": 0 | 15 | 30 | 60 | 120
    }
    Reply ONLY with valid JSON.
""").strip()

def get_model_action(client: OpenAI, obs: dict) -> tuple[dict, str]:
    user_prompt = f"State: {json.dumps(obs)}"
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=150,
        )
        text = (completion.choices[0].message.content or "").strip()
        text = text.replace("```json", "").replace("```", "").strip()
        action_dict = json.loads(text)
        return action_dict, text
    except Exception as exc:
        fallback = {"decision": "skip", "notification_type": "system", "urgency": "low", "schedule_delay_mins": 0}
        return fallback, json.dumps(fallback)

async def run_task(client: OpenAI, http_client: httpx.AsyncClient, task_name: str):
    rewards: List[float] = []
    steps_taken = 0
    success = False
    score = 0.0
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
    
    try:
        # Reset Environment via API
        res = await http_client.post(f"{ENV_API_URL}/reset", json={"task": task_name})
        res.raise_for_status()
        obs_data = res.json().get("observation", {})
        done = obs_data.get("done", False)
        
        while not done:
            steps_taken += 1
            action_dict, _ = get_model_action(client, obs_data)
            
            try:
                # Step Environment via API
                step_res = await http_client.post(f"{ENV_API_URL}/step", json=action_dict)
                step_res.raise_for_status()
                step_data = step_res.json()
                
                obs_data = step_data.get("observation", {})
                reward = step_data.get("reward", 0.0)
                done = step_data.get("done", False)
                error = None
            except Exception as e:
                error = str(e)
                done = True
                reward = 0.0
            
            rewards.append(reward)
            action_log_str = json.dumps(action_dict, separators=(',', ':'))
            log_step(step=steps_taken, action=action_log_str, reward=reward, done=done, error=error)
            
            if done or error:
                break
                
        # Grade via API
        grade_res = await http_client.get(f"{ENV_API_URL}/grader")
        grade_res.raise_for_status()
        score = grade_res.json().get("score", 0.0)
        success = score > 0.0
        
    except Exception as e:
        print(f"[ERROR] API Call Failed: {e}")
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    async with httpx.AsyncClient(timeout=30.0) as http_client:
        for task in TASKS:
            await run_task(client, http_client, task)

if __name__ == "__main__":
    asyncio.run(main())
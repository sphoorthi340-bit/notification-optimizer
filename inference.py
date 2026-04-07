import asyncio
import os
import textwrap
import json
from typing import List, Optional
from openai import OpenAI

from server.my_environment import NotificationEnvironment
from models import NotificationAction

API_KEY = os.getenv("HF_TOKEN") or "dummy_key"
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK = "notification-optimizer"

TASKS = ["easy", "medium", "hard", "night_shift", "deal_chaser"]

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an AI agent managing Meta's push notifications to maximize engagement while avoiding user opt-outs.
    You will receive a JSON observation of the user's state.
    You must output a JSON object representing your action.
    
    Valid Action Schema:
    {
      "decision": "send" | "skip" | "schedule",
      "notification_type": "social" | "promo" | "system" | "reco",
      "urgency": "silent" | "low" | "medium" | "high",
      "schedule_delay_mins": 0 | 15 | 30 | 60 | 120
    }
    
    Reply ONLY with valid JSON. Do not include markdown formatting or explanations.
    """
).strip()

def get_model_action(client: OpenAI, obs: dict) -> NotificationAction:
    user_prompt = f"Current User State: {json.dumps(obs)}"
    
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
        return NotificationAction(**action_dict), text
    except Exception as exc:
        fallback = NotificationAction(decision="skip")
        return fallback, str(fallback.dict())

async def run_task(client: OpenAI, task_name: str):
    env = NotificationEnvironment()
    obs = env.reset(task=task_name)
    
    rewards: List[float] = []
    steps_taken = 0
    success = False
    score = 0.0
    
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
    
    try:
        while not obs.done:
            steps_taken += 1
            action, raw_action_str = get_model_action(client, obs.dict())
            
            try:
                obs = env.step(action)
                error = None
            except Exception as e:
                error = str(e)
            
            reward = obs.last_reward
            rewards.append(reward)
            
            action_log_str = json.dumps(action.dict(), separators=(',', ':'))
            log_step(step=steps_taken, action=action_log_str, reward=reward, done=obs.done, error=error)
            
            if obs.done or error:
                break
                
        grade_data = env.grade()
        score = grade_data["score"]
        success = score > 0.0
        
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    for task in TASKS:
        await run_task(client, task)

if __name__ == "__main__":
    asyncio.run(main())
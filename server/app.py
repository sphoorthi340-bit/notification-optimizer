print("🔥 NEW BUILD LOADED")
"""
server/app.py - FastAPI application for Notification Optimizer.
"""

import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Request
from models import NotificationAction, NotificationObservation
from my_environment import NotificationEnvironment
from fastapi.responses import JSONResponse

app = FastAPI(title="Notification Optimizer", version="1.0.0")

# Global environment and a lock to prevent concurrent evaluation corruption
env = NotificationEnvironment()
env_lock = asyncio.Lock()


@app.get("")
@app.get("/")
def root():
    return JSONResponse(
        content={
            "status": "ok",
            "message": "Notification Optimizer API is live",
            "name": "Notification Optimizer",
            "endpoints": ["/health", "/tasks", "/reset", "/step", "/state", "/grader", "/baseline"],
            "docs": "/docs",
            "space": "https://huggingface.co/spaces/shanx0545/notification-optimizer"
        }
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tasks")
def get_tasks():
    return {
        "tasks": [
            {"id": "easy",        "name": "The Receptive Sprint",   "max_steps": 15, "difficulty": "easy"},
            {"id": "medium",      "name": "The Persona Gauntlet",   "max_steps": 15, "difficulty": "medium"},
            {"id": "hard",        "name": "The Retention Marathon", "max_steps": 30, "difficulty": "hard"},
            {"id": "night_shift", "name": "The Night Shift",        "max_steps": 20, "difficulty": "medium"},
            {"id": "deal_chaser", "name": "The Deal Chaser",        "max_steps": 20, "difficulty": "medium"}
        ],
        "action_schema": NotificationAction.model_json_schema()
    }


@app.post("/reset")
async def reset(request: Request):
    """
    Accepts POST with:
      - No body at all
      - Empty body ""
      - {}
      - {"task": "hard"}
    All cases are handled safely.
    """
    task_name = "easy"  # safe default
    try:
        body = await request.json()
        if body and isinstance(body, dict) and body.get("task"):
            task_name = body["task"]
    except Exception:
        # Catches: empty body, missing Content-Type, malformed JSON — all fine
        pass

    async with env_lock:
        obs = env.reset(task=task_name)
        obs_data = obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict()
        return {
            "observation": obs_data,
            "task": task_name
        }


@app.post("/step")
async def step_env(action: dict):
    async with env_lock:
        try:
            action_obj = NotificationAction(**action)
            obs, reward, done, info = env.step(action_obj)
            obs_data = obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict()
            return {
                "observation": obs_data,
                "reward": reward,
                "done": done,
                "info": info
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))


@app.get("/state")
async def state():
    async with env_lock:
        if env.current_obs is None:
            raise HTTPException(status_code=400, detail="Call /reset first")
        obs = env.state()
        obs_data = obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict()
        return {"observation": obs_data}


@app.get("/grader")
async def grader():
    async with env_lock:
        if env.current_obs is None:
            raise HTTPException(status_code=400, detail="Call /reset first")
        return env.grade()


@app.get("/baseline")
def baseline():
    try:
        from llm_agent import rule_based_policy
    except ImportError:
        return {"error": "llm_agent.py not found"}

    baseline_env = NotificationEnvironment()
    results = {}
    for task in ["easy", "medium", "hard", "night_shift", "deal_chaser"]:
        obs = baseline_env.reset(task=task)
        done = False
        while not done:
            obs_dict = obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict()
            action_dict, _ = rule_based_policy(obs_dict)
            action_obj = NotificationAction(**action_dict)
            obs, reward, done, info = baseline_env.step(action_obj)
        results[task] = baseline_env.grade()
    return results


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()

    
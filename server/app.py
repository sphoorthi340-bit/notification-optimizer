print("🔥 NEW BUILD LOADED")
"""
server/app.py - FastAPI application for Notification Optimizer.
"""

import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from models import NotificationAction, NotificationObservation
from server.my_environment import NotificationEnvironment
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
            {
                "id": "easy",
                "name": "The Receptive Sprint",
                "description": "Optimize notifications for a Power User over 15 steps.",
                "max_steps": 15,
                "difficulty": "easy"
            },
            {
                "id": "medium",
                "name": "The Persona Gauntlet",
                "description": "Handle 3 rotating personas over 15 steps.",
                "max_steps": 15,
                "difficulty": "medium"
            },
            {
                "id": "hard",
                "name": "The Retention Marathon",
                "description": "Recover a pre-fatigued Social Butterfly over 30 steps.",
                "max_steps": 30,
                "difficulty": "hard"
            },
            {
                "id": "night_shift",
                "name": "The Night Shift",
                "description": "Optimize for a Night Owl — only active 10PM-4AM. Learn strict temporal patterns.",
                "max_steps": 20,
                "difficulty": "medium"
            },
            {
                "id": "deal_chaser",
                "name": "The Deal Chaser",
                "description": "Serve a Deal Hunter — only promo works. Send during 9AM and 6PM windows.",
                "max_steps": 20,
                "difficulty": "medium"
            }

        ],
        "action_schema": NotificationAction.model_json_schema()
    }


class ResetRequest(BaseModel):
    task: Optional[str] = "easy"

@app.post("/reset")
async def reset(request: Optional[ResetRequest] = None):
    # This logic handles cases where the validator sends NO body at all
    task_name = "easy" # Default fallback
    if request and request.task:
        task_name = request.task
    
    async with env_lock:
        obs = env.reset(task=task_name)
        return {
            "observation": obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict(),
            "task": task_name
        }


@app.post("/step")
async def step_env(action: dict):
    async with env_lock:
        try:
            action_obj = NotificationAction(**action)
            # Unpack the 4 tuple items
            obs, reward, done, info = env.step(action_obj)
            
            return {
                "observation": obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict(),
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
        return {"observation": obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict()}


@app.get("/grader")
async def grader():
    async with env_lock:
        if env.current_obs is None:
            raise HTTPException(status_code=400, detail="Call /reset first")
        return env.grade()


@app.get("/baseline")
def baseline():
    # Instantiate a completely fresh environment just for the baseline test
    # This completely prevents it from polluting the global state!
    try:
        from llm_agent import rule_based_policy
    except ImportError:
        return {"error": "llm_agent.py not found. Skipping baseline."}
        
    baseline_env = NotificationEnvironment()
    results = {}
    
    for task in ["easy", "medium", "hard", "night_shift", "deal_chaser"]:
        obs = baseline_env.reset(task=task)
        done = False
        while not done:
            obs_dict = obs.model_dump() if hasattr(obs, 'model_dump') else obs.dict()
            action_dict, _ = rule_based_policy(obs_dict)
            action_obj = NotificationAction(**action_dict)
            
            # Safely unpack the tuple
            obs, reward, done, info = baseline_env.step(action_obj)
            
        results[task] = baseline_env.grade()
    return results


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
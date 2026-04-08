print("🔥 NEW BUILD LOADED")
"""
server/app.py - FastAPI application for Notification Optimizer.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from models import NotificationAction, NotificationObservation
from server.my_environment import NotificationEnvironment

app = FastAPI(title="Notification Optimizer", version="1.0.0")
from fastapi.responses import JSONResponse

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

env = NotificationEnvironment()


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
def reset(request: ResetRequest):
    obs = env.reset(task=request.task)
    return {
        "observation": obs.dict(),
        "task": request.task
    }


@app.post("/step")
async def step_env(action: dict):
    global env
    try:
        action_obj = NotificationAction(**action)
        # Unpack the 4 tuple items
        obs, reward, done, info = env.step(action_obj)
        
        return {
            "observation": obs.model_dump(),
            "reward": reward,
            "done": done,
            "info": info
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state")
def state():
    if env.current_obs is None:
        raise HTTPException(status_code=400, detail="Call /reset first")
    return {"observation": env.state().dict()}


@app.get("/grader")
def grader():
    if env.current_obs is None:
        raise HTTPException(status_code=400, detail="Call /reset first")
    return env.grade()


@app.get("/baseline")
def baseline():
    from llm_agent import rule_based_policy
    results = {}
    for task in ["easy", "medium", "hard"]:
        obs = env.reset(task=task)
        done = False
        while not done:
            obs_dict = obs.dict()
            action, _ = rule_based_policy(obs_dict)
            obs = env.step(action)
            done = obs.done
        results[task] = env.grade()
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
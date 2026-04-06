---
title: Notification Optimizer
emoji: 🔔
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
app_port: 7860
---

# 🔔 Notification Optimizer — OpenEnv RL Environment

> Meta sends 3+ billion push notifications daily. Every send is a bet:
> too many → user opts out permanently. Too few → missed engagement.
> This environment trains an AI agent to master that exact tradeoff.

---

## 🎯 The Problem

Notification fatigue is one of the most critical challenges in large-scale
social platforms. A single bad notification at 3AM to a sleeping user can
trigger a permanent opt-out — losing that user's engagement forever.

This environment simulates Meta's notification decision system at the
individual user level, where an RL agent learns:
- **WHEN** to send (time of day, user activity state)
- **WHAT** to send (social, promo, system, recommendation)
- **HOW URGENTLY** to present it (silent, low, medium, high)
- **WHETHER** to send at all (sometimes skipping is the right move)

The key insight: **a well-timed skip is worth more than a poorly-timed send.**

---

## 🧠 What Makes This Environment Complex

### 22-Dimensional State Space
The agent observes a rich state covering 7 dimensions of user reality:

| Group | Fields | What It Captures |
|-------|--------|-----------------|
| Temporal | hour, day, phase, weekend | When the user is active |
| Identity | user_id, persona_type | Who the user is |
| Behavioral | activity_level, session_active, ignores | What the user is doing |
| History | notifs_1h, notifs_24h, open_rate_7d | Recent notification patterns |
| Per-Type Fatigue | fatigue_social, fatigue_promo, fatigue_system, fatigue_reco | Type-specific burnout |
| Content | freshness_score, pending_types | What content is available |
| Risk | opt_out_risk_score | Probability of permanent opt-out |

### Per-Content-Type Fatigue (Key Differentiator)
Unlike naive systems that track total notification count, this environment
models fatigue **independently per content type**. A user fatigued on
promotional content can still engage enthusiastically with social updates.

fatigue_social:  0.85  ← burned out on friend updates
fatigue_promo:   0.02  ← still receptive to deals
fatigue_system:  0.10  ← neutral on app updates
fatigue_reco:    0.45  ← moderately tired of recommendations
global_fatigue:  0.42  ← weighted average

### 5 Distinct Human Personas
Each user persona has unique psychology, active hours, content preferences,
and opt-out thresholds — requiring genuinely different agent strategies:

| Persona | Active Hours | Loves | Hates | Opt-Out Threshold |
|---------|-------------|-------|-------|-------------------|
| Power User | 6AM–11PM | social, reco | — | 0.90 (very tolerant) |
| Casual | 12–2PM, 7–10PM | social | promo | 0.55 (moderate) |
| Night Owl | 10PM–4AM | reco, system | 8AM–11AM | 0.65 |
| Deal Hunter | 9–11AM, 6–8PM | promo (2×) | social (0.05×) | 0.45 (low) |
| Social Butterfly | 10AM–10PM | social (1.8×) | promo (0.02×) | 0.40 (lowest) |

### Multi-Objective Reward Function
The reward signal reflects real business objectives:
reward = 0.6 × engagement + 0.3 × retention + 0.1 × revenue
engagement: opened_and_clicked=+1.5, opened=+1.0,
dismissed=-0.3, ignored=-0.5, opted_out=-3.0
retention:  smart_skip_when_fatigued=+0.2, opt_out=-2.0
revenue:    promo_clicked=+0.8

Smart skipping is rewarded — the agent learns that restraint builds
long-term retention, while spam destroys it permanently.

---

## ⚡ Action Space

| Field | Values | Description |
|-------|--------|-------------|
| `decision` | send, skip, schedule | Core decision |
| `notification_type` | social, promo, system, reco | Content category |
| `urgency` | silent, low, medium, high | Presentation intensity |
| `schedule_delay_mins` | 0, 15, 30, 60, 120 | Delay in minutes |

**240 distinct action combinations** (3 × 4 × 4 × 5)

---

## 🎮 The 5 Tasks

Each task tests a fundamentally different agent capability:

### Task 1 — Easy: "The Receptive Sprint"
- **Persona:** Power User (high tolerance, wide active window)
- **Steps:** 15
- **Agent Must Learn:** Basic timing and type matching
- **Unique Mechanic:** In-session engagement boost (+0.30 when app is open)
- **Random Score:** ~0.32 | **Good Agent:** ~0.65+

### Task 2 — Medium: "The Persona Gauntlet"
- **Persona:** Rotates every 5 steps: Casual → Deal Hunter → Night Owl
- **Steps:** 15
- **Agent Must Learn:** Read `persona_type` field and completely switch strategy mid-episode
- **Unique Mechanic:** Strategy that works for Casual HURTS Deal Hunter
- **Random Score:** ~0.25 | **Good Agent:** ~0.75+

### Task 3 — Hard: "The Retention Marathon"
- **Persona:** Social Butterfly (lowest opt-out threshold: 0.40)
- **Starting State:** `global_fatigue = 0.45` (pre-fatigued!)
- **Steps:** 30
- **Agent Must Learn:** Strategic skipping to RECOVER fatigue while earning rewards
- **Unique Mechanic:** Opt-out = immediate score of 0.0, no partial credit
- **Random Score:** ~0.00 | **Good Agent:** ~0.55+

### Task 4 — Medium: "The Night Shift"
- **Persona:** Night Owl (active 10PM–4AM only)
- **Steps:** 20
- **Agent Must Learn:** Strict temporal awareness — morning sends trigger maximum frustration
- **Unique Mechanic:** 8AM–11AM sends get 0.05× engagement multiplier
- **Random Score:** ~0.35 | **Good Agent:** ~0.70+

### Task 5 — Medium: "The Deal Chaser"
- **Persona:** Deal Hunter (2× promo multiplier, 0.05× social multiplier)
- **Steps:** 20
- **Agent Must Learn:** Type precision — social sends are guaranteed ignores
- **Unique Mechanic:** Promo at 9AM or 6PM gets +0.40 engagement bonus
- **Random Score:** ~0.20 | **Good Agent:** ~0.60+

---

## 📈 Baseline Scores

Scores from running 100 episodes each with rule-based and random policies:
| Task | Random Agent | Rule-Based Agent | LLM Agent |
|------|-------------|-----------------|-----------|
| easy | ~0.32 | 0.5380 | TBD |
| medium | ~0.25 | 0.7502 | TBD |
| hard | ~0.00 | 0.6081 | TBD |
| night_shift | ~0.35 | 0.7286 | TBD |
| deal_chaser | ~0.20 | 0.5320 | TBD |
| **Average** | **~0.22** | **0.6314** | **TBD** |

The hard task random score of ~0.00 confirms the environment is
genuinely challenging — random behavior almost always triggers an opt-out.

---

## 🚀 Quick Start

### Install
```bash
pip install openenv-core fastapi uvicorn pydantic numpy anthropic httpx
```

### Run Server
```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### Test Endpoints
```bash
curl http://localhost:8000/health
curl http://localhost:8000/tasks
curl -X POST http://localhost:8000/reset \
     -H "Content-Type: application/json" \
     -d '{"task": "easy"}'
```

### Run Baseline Inference
```bash
# Local mode (no server needed)
python inference.py

# Against deployed server
python inference.py --url https://YOUR_HF_SPACE.hf.space
```

---

## 🐍 Run an Episode (Python)
```python
from server.my_environment import NotificationEnvironment
from models import NotificationAction

env = NotificationEnvironment()
obs = env.reset(task="easy")

while not obs.done:
    # Smart rule: send social during day, skip at night
    hour = obs.hour_of_day
    fatigue = obs.global_fatigue
    
    if fatigue > 0.55 or hour in range(0, 6):
        action = NotificationAction(decision="skip")
    else:
        action = NotificationAction(
            decision="send",
            notification_type="social",
            urgency="medium" if obs.content_freshness_score > 0.7 else "low",
            schedule_delay_mins=0
        )
    
    obs = env.step(action)
    print(f"Step {obs.step_count}: reward={obs.last_reward:.3f} "
          f"fatigue={obs.global_fatigue:.3f} done={obs.done}")

result = env.grade()
print(f"Final Score: {result['score']}")
```

---

## 🏗️ Architecture:
┌─────────────────────────────────────────────┐
│           FastAPI Server (port 7860)         │
│                                             │
│  /reset /step /state /tasks /grader         │
│              │                              │
│    NotificationEnvironment                  │
│              │                              │
│       UserSimulator                         │
│     ┌────────┼────────┐                    │
│     ▼        ▼        ▼                    │
│  Persona  Fatigue  Behavior                 │
│  Engine   Engine   Engine                   │
└─────────────────────────────────────────────┘
---

## 📁 Project Structure:
notification_optimizer/
├── models.py                    # Action + Observation types (22 fields)
├── openenv.yaml                 # Environment registration (5 tasks)
├── inference.py                 # Baseline demo script
├── README.md                    # This file
└── server/
├── app.py                   # FastAPI endpoints
├── my_environment.py        # Core reset/step/grade logic
├── simulator.py             # Episode orchestrator
├── persona_engine.py        # 5 user personas
├── fatigue_engine.py        # Per-type fatigue modeling
├── behavior_engine.py       # User response simulation
└── grader.py                # 5 task graders

---

## 🐳 Docker
```bash
docker build -t notification-optimizer \
  -f server/Dockerfile .

docker run -p 7860:7860 notification-optimizer
```

---

## 🤗 HuggingFace Space

Live demo: https://huggingface.co/spaces/shanx0545/notification-optimizer
```bash
# Test deployed environment
curl https://YOUR_HF_SPACE.hf.space/health
python inference.py --url https://YOUR_HF_SPACE.hf.space
```

---

## 💡 Key Insight for Judges

> "The agent discovers that promotional notifications should be
> suppressed for fatigue-sensitive users like Social Butterfly,
> while power users benefit from frequent social updates during
> active sessions. This mirrors exactly how Meta's real notification
> ranking systems must balance short-term engagement against
> long-term user retention."

---

## 📦 Dependencies

- Python 3.11+
- openenv-core
- fastapi + uvicorn
- pydantic
- numpy
- anthropic (LLM agent only)
- httpx (inference script)

---

*Built for the Meta PyTorch OpenEnv Hackathon 2026*
*Team: Praxis*
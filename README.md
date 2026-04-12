# Notification Optimizer — OpenEnv Hackathon Submission

> **An intelligent notification agent that reads human context, infers user psychology from behavioral history, and makes nuanced delivery decisions that no rule-based system can replicate.**

---

## The Problem with Rule-Based Notifications

Every major notification system today runs on rules: *if the user is active, send; if it's after 10PM, don't; if they've ignored 3 in a row, pause for an hour.* These rules feel logical, but they collapse the moment real human complexity enters the picture.

Consider what rules cannot do:

- A user who ignores every promo but opens every social notification — a rule sees "3 consecutive ignores" and goes silent. An intelligent agent reads the pattern and infers: *send social, never promo.*
- A user with 7 sends left across 5 days, with a peak engagement window on Day 7 — a rule fires whenever conditions are "ok." An intelligent agent reads the upcoming calendar and **holds budget** for the moment that matters.
- A user who loves social content — but is currently in a work meeting. A rule checks the preference profile and sends. An intelligent agent reads the situational context and stays silent.

These are not edge cases. They are the default human experience. **Notification Optimizer is built around the premise that solving them requires language understanding, not lookup tables.**

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   OpenEnv HTTP Server                        │
│              FastAPI + openenv-core (app.py)                 │
│                                                             │
│   ┌─────────────────────────────────────────────────────┐   │
│   │            NotificationEnvironment                  │   │
│   │         TaskSimulatorRouter                         │   │
│   │                                                     │   │
│   │  ┌──────────┐ ┌───────────┐ ┌────────────────────┐ │   │
│   │  │Archivist │ │ Scheduler │ │    Negotiator       │ │   │
│   │  └──────────┘ └───────────┘ └────────────────────┘ │   │
│   │  ┌─────────────────┐ ┌───────────────────────────┐ │   │
│   │  │  Firefighter    │ │       Sommelier            │ │   │
│   │  └─────────────────┘ └───────────────────────────┘ │   │
│   └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                           ▲  HTTP  ▼
┌─────────────────────────────────────────────────────────────┐
│                   Inference Engine                          │
│      inference.py — async httpx client                      │
│      LLM: Groq / llama-3.1-8b-instant (near-zero latency)   │
└─────────────────────────────────────────────────────────────┘
```

The server exposes the standard OpenEnv `/reset`, `/step`, and session-management endpoints. The `TaskSimulatorRouter` dynamically instantiates the correct simulator per task and routes all calls through the unified `NotificationEnvironment` interface. The inference engine is fully async, supports single-task (`--task`) and full-suite runs, and gracefully falls back to a rule-based policy when the LLM is unavailable.

---

## The 5 Tasks — Why Each One Requires LLM Reasoning

### Task 1: The Archivist

**What it is:** The user's persona type is hidden. The agent receives no preference scores, no affinity labels — only a growing plain-English log of past sends and their outcomes: *"Step 1: sent promo at 9AM — ignored. Step 2: sent social at 10AM — opened. Step 3: sent promo again — ignored."*

**Why rule-based fails:** There is no lookup table to consult. The agent has no `persona_type` field to match against a strategy map. A rule-based agent, stripped of the persona label it depends on, has no signal to act on and defaults to random behavior.

**Why LLM reasoning is required:** The agent must read the `history_summary` as narrative, extract the pattern ("this user consistently opens social and ignores promo"), infer a latent preference, and act on that inference — exactly the kind of reading-comprehension-driven decision-making that distinguishes language models from classifiers. By step 5, the `situation` field provides enough behavioral evidence for an LLM to name the likely user archetype and adapt. A rule-based agent at step 5 is no smarter than at step 1.

**Score gap (rule-based vs. LLM):** `[INSERT BASELINE NUMBERS]`

---

### Task 2: The Scheduler

**What it is:** The agent has exactly **10 sends** to spend across a 7-day episode (35 steps). Each observation includes an `upcoming_windows` field describing the quality of future days in plain English: *"Day 4: user travelling — unavailable all day. Day 5: peak window 7–9PM. Day 6: active afternoon. Day 7: highest engagement day of the week."*

**Why rule-based fails:** A reactive rule fires when current conditions are "acceptable." It will burn through budget on Days 1–3 because conditions are technically ok, and arrive at Day 7 — the highest-value window — with zero sends remaining. This is not a subtle failure: it is a structural inability to reason about the future.

**Why LLM reasoning is required:** The agent must read the `upcoming_windows` narrative, weigh the opportunity cost of spending budget now versus saving it, and make a planning decision that sacrifices short-term reward for long-term optimality. This requires understanding natural language descriptions of future states and reasoning about scarcity — a fundamentally non-reactive cognitive task that no rule-based scheduler can perform without knowing the exact future (which it doesn't).

**Score gap (rule-based vs. LLM):** `[INSERT BASELINE NUMBERS]`

---

### Task 3: The Negotiator

**What it is:** Two live score axes are visible in every observation: `user_score` (satisfaction, opt-out risk) and `business_score` (engagement KPIs). Each step, the `tension` field describes the exact trade-off in plain English: *"User satisfaction at 0.42 and declining — opt-out risk is elevated. Business KPI still needs 2 more conversions. Sending now boosts business but may trigger churn."* The `available_action` field states both outcomes explicitly: *"Send: business\_score +0.15, user\_score −0.10. Skip: user recovers +0.06, business stalls."*

**Why rule-based fails:** A rule-based agent can optimise one axis — but doing so destroys the other. "Always send when business\_score is low" triggers opt-out. "Always protect user\_score" flatlines engagement. The Pareto-optimal path requires context-sensitive trade-off reasoning: sometimes sacrifice a little user comfort for a critical business conversion; sometimes absorb a business stall to prevent churn. No fixed rule captures this — the right answer changes every step based on the magnitude and direction of both axes simultaneously.

**Why LLM reasoning is required:** The agent must read the `tension` field, assess which axis is more endangered, weigh the stakes of each available action, and make a nuanced judgment call. This is the kind of multi-objective reasoning under uncertainty that defines strategic decision-making — and that language models, trained on human argumentation and trade-off analysis, handle naturally.

**Score gap (rule-based vs. LLM):** `[INSERT BASELINE NUMBERS]`

---

### Task 4: The Firefighter

**What it is:** Each step, 5 notifications arrive simultaneously in a queue. The agent must triage them: select exactly **one to send now**, **one to schedule for later**, and **three to discard**. Urgency is embedded entirely in the description text — not in any numeric field. Queue item example: `{id: "n1", type: "system", desc: "Password expires in 2 hours", age_mins: 5}`.

**Why rule-based fails:** There is no urgency number to sort on. The rule-based agent sees `type: "system"` and treats it the same as a stale `type: "system"` reco from 3 hours ago. It cannot distinguish *"Password expires in 2 hours"* (critical, time-sensitive) from *"You might enjoy these articles"* (evergreen, low-priority) — because that distinction lives in the description string, which rules cannot parse. A rule that sends the first system alert it sees will sometimes get lucky; a rule that sends the newest item will sometimes discard the most critical one. Neither achieves consistent correct triage.

**Why LLM reasoning is required:** The agent must read each notification description and apply real-world knowledge to judge urgency — that an expiring password is more critical than a flash sale, that a security alert outranks a social tag, that a 2-hour-old promo loses value while a friendship tag does not. This is common-sense natural language understanding: exactly what LLMs are trained for and what no rule system can replicate without hand-coding every possible description string.

**Score gap (rule-based vs. LLM):** `[INSERT BASELINE NUMBERS]`

---

### Task 5: The Sommelier

**What it is:** One user, fixed preferences — but `current_context` rotates every 3 steps: gym, work meeting, driving, dinner, watching a movie. The optimal notification type and timing depends entirely on reading the context description. A user with high social affinity and moderate deal interest is still the wrong target for a social notification during a work meeting.

**Why rule-based fails:** The rule-based agent reads `social_affinity: high` and sends social content. It cannot see the `current_context` field as relevant because context is expressed in language, not structured as a feature it knows how to route on. The moment the user enters a meeting, the preference profile actively misleads the rule-based agent into the wrong action. The score penalty for sending during `driving` or `watching_movie` contexts is severe — and the rule-based agent incurs it repeatedly.

**Why LLM reasoning is required:** The agent must read *"User is in a work meeting. Phone likely face-down. High cost of interruption. Only critical system alerts are appropriate — all others should be skipped."* — and override the preference profile entirely based on situational context. This is the core competency of socially intelligent communication: knowing when to stay silent even when you have something the other person would normally want. It requires reading and understanding natural language situational cues, not matching features against a lookup table.

**Score gap (rule-based vs. LLM):** `[INSERT BASELINE NUMBERS]`

---

## Score Gap Summary

| Task | Rule-Based Score | LLM Score | Delta |
|---|---|---|---|
| Archivist | `[TBD]` | `[TBD]` | `[TBD]` |
| Scheduler | `[TBD]` | `[TBD]` | `[TBD]` |
| Negotiator | `[TBD]` | `[TBD]` | `[TBD]` |
| Firefighter | `[TBD]` | `[TBD]` | `[TBD]` |
| Sommelier | `[TBD]` | `[TBD]` | `[TBD]` |
| **Average** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |

*Scores from offline `env.grade()` evaluation. Rule-based agent uses the same action loop with the LLM replaced by a deterministic policy that reads only numeric fields.*

---

## Setup & Execution

### Prerequisites

```bash
pip install -r requirements.txt
```

Set your Groq API key as an environment variable:

```bash
# Windows
set GROQ_API_KEY=your_key_here

# macOS / Linux
export GROQ_API_KEY=your_key_here
```

### Running the Server

```bash
# Start the OpenEnv server locally
python app.py

# Server will be available at http://localhost:7860
# Health check: curl http://localhost:7860/health
```

### Running the Inference Agent

```bash
# Run all 5 tasks end-to-end
python inference.py --url http://localhost:7860

# Run a single task for debugging
python inference.py --url http://localhost:7860 --task firefighter

# Run against deployed HuggingFace Space
python inference.py --url https://shanx0545-notification-optimizer.hf.space
```

### Expected Output

```
[START] task=archivist env=notification-optimizer model=llama-3.1-8b-instant
[STEP] step=1 action=send/social reward=1.50 done=false
[STEP] step=2 action=skip/social reward=0.30 done=false
...
[END] task=archivist score=0.6840 steps=20

[SUMMARY]
  task=archivist    score=0.6840 (PASS)
  task=scheduler    score=0.5920 (PASS)
  task=negotiator   score=0.6110 (PASS)
  task=firefighter  score=0.7230 (PASS)
  task=sommelier    score=0.6450 (PASS)

[OVERALL] passed=5/5 avg_score=0.6510
```

### Offline Grading (Judges)

The `NotificationEnvironment` exposes a standard `env.grade()` method compatible with the OpenEnv judging framework. All 5 task graders are registered and callable without any additional setup.

```python
from my_environment import NotificationEnvironment

env = NotificationEnvironment()
env.reset(options={"task": "firefighter"})
# ... run episode ...
result = env.grade()
print(result)  # {"score": 0.72, "breakdown": {...}, "task": "firefighter"}
```

---

## Repository Structure

```
notification_optimizer/
├── app.py                  # FastAPI OpenEnv server, create_app() setup
├── my_environment.py       # NotificationEnvironment + TaskSimulatorRouter
├── simulator.py            # 5 task simulators (Archivist, Scheduler, ...)
├── models.py               # Pydantic observation schemas per task
├── grader.py               # grade_*() functions for all 5 tasks
├── openenv.yaml            # Task definitions, metadata, reward thresholds
├── inference.py            # Async LLM agent (Groq/llama-3.1-8b-instant)
└── requirements.txt
```

---

## Team

**Team NotifyAI** — Meta PyTorch OpenEnv Hackathon 2025

HuggingFace Space: `https://huggingface.co/spaces/shanx0545/notification-optimizer`
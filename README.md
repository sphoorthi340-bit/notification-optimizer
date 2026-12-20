# Notification Optimizer — decision environments

**Team Praxis** · Meta PyTorch OpenEnv Hackathon 2025

Five implemented Python tasks explore notification timing, content, tradeoffs and queue triage. The public lab is a bounded replay with manual decisions; no trained inference or superiority over a rule-based baseline is established.

![Working decision environment](docs/lab/preview-1440.png)

Try Scheduler: spend a send or hold it and inspect the reward. Switch to Negotiator and send repeated promos to see the implemented opt-out condition. Reset restores seed 42. Each browser owns its replay position.

```mermaid
flowchart LR
  Sim[Actual Python task simulator] --> Export[Seeded copied-state branches]
  Export --> Fixture[Versioned bounded replay]
  Fixture --> Browser[Independent browser decisions]
  SDK[OpenEnv SDK / HTTP] -. separate unresolved multi-user isolation .-> Server[Process-global episode]
```

| Component | Technology / purpose | Boundary |
|---|---|---|
| Task state and rewards | Python `server/simulator.py` | Current implementation, no external models |
| Export | `server/export_replay.py` | Scheduler full seven days, other tasks limited depth |
| Public UI | Static browser replay | Manual decisions, no shared server state |
| SDK | OpenEnv 0.3 wrapper | Process-global state is unsuitable for concurrent public users |

Six Python tests pass locally; four optional SDK tests were skipped because OpenEnv was not installed in the local test interpreter. The new fixture check independently verifies Scheduler rewards, Negotiator first reward and opt-out, all transition totals and exact exported states. SDK/HTTP parity and server isolation remain separate open checks. Fatigue helper code is not part of these five task simulators and is not represented as an effect in the lab.

Run `python -m server.export_replay`, `python -m unittest discover -s tests -v` and `python -m http.server 3000 --directory docs/lab`. The existing portfolio Pages catalogue will distribute the static lab. Rollback restores the prior portfolio artifact. No API keys, external model calls, keepalive traffic or paid host are needed.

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
│      LLM: HuggingFace Serverless / Meta-Llama-3.1-8B        │
└─────────────────────────────────────────────────────────────┘
```

The server exposes the standard OpenEnv `/reset`, `/step`, and session-management endpoints. The `TaskSimulatorRouter` dynamically instantiates the correct simulator per task and routes all calls through the unified `NotificationEnvironment` interface. The inference engine is fully async, supports single-task (`--task`) and full-suite runs, and gracefully falls back to a deterministic rule-based policy when the LLM is unavailable.

---

## Key Engineering Decisions

### Singleton State Pattern (Critical)

OpenEnv's FastAPI server runs `/reset` and `/step` inside a thread-pool executor, which frequently constructs fresh `NotificationEnvironment` instances per request. Any state stored on `self` would be silently lost between calls.

**Fix:** ALL mutable episode state lives in module-level globals (`_ROUTER`, `_CURRENT_TASK`, `_STEP_COUNT`, etc.). `NotificationEnvironment` is a stateless thin shell that reads and writes these globals. This is documented at the top of `my_environment.py` with explicit rules to prevent regression.

### Reward-in-Observation Pattern

The OpenEnv framework calls `serialize_observation(observation)` → `observation.model_dump()` on whatever `step()` returns. Returning a tuple causes `AttributeError: 'tuple' has no attribute 'model_dump'` → 500.

**Fix:** `step()` returns **only** a `NotificationObservation`. Reward and done are packed into `obs.last_reward` and `obs.done`, which the framework reads from the serialised JSON dict.

### Per-Content-Type Fatigue (Differentiator)

Rather than a single global fatigue score, we track 4 independent per-type fatigue values (`fatigue_social`, `fatigue_promo`, `fatigue_system`, `fatigue_reco`). A user fatigued on promos can still be highly engaged with social content — a distinction that single-score systems miss entirely and that LLMs can reason about naturally.

---

## The 5 Tasks — Why Each One Requires LLM Reasoning

### Task 1: The Archivist

**What it is:** The user's persona type is hidden. The agent receives no preference scores, no affinity labels — only a growing plain-English log of past sends and their outcomes: *"Step 1: sent promo at 9AM — ignored. Step 2: sent social at 10AM — opened. Step 3: sent promo again — ignored."*

**Why rule-based fails:** There is no lookup table to consult. The agent has no `persona_type` field to match against a strategy map. A rule-based agent, stripped of the persona label it depends on, has no signal to act on and defaults to random behaviour.

**Why LLM reasoning is required:** The agent must read the `history_summary` as narrative, extract the pattern ("this user consistently opens social and ignores promo"), infer a latent preference, and act on that inference — exactly the kind of reading-comprehension-driven decision-making that distinguishes language models from classifiers.

---

### Task 2: The Scheduler

**What it is:** The agent has exactly **10 sends** to spend across a 7-day episode (35 steps). Each observation includes an `upcoming_windows` field describing the quality of future days in plain English: *"Day 4: user travelling — unavailable all day. Day 5: peak window 7–9PM. Day 7: highest engagement day of the week."*

**Why rule-based fails:** A reactive rule fires when current conditions are "acceptable." It will burn through budget on Days 1–3 because conditions are technically ok, and arrive at Day 7 — the highest-value window — with zero sends remaining.

**Why LLM reasoning is required:** The agent must read the `upcoming_windows` narrative, weigh opportunity cost, and make a planning decision that sacrifices short-term reward for long-term optimality. This requires understanding natural language descriptions of future states and reasoning about scarcity — a fundamentally non-reactive cognitive task.

---

### Task 3: The Negotiator

**What it is:** Two live score axes are visible in every observation: `user_score` (satisfaction, opt-out risk) and `business_score` (engagement KPIs). Each step, the `tension` field describes the exact trade-off in plain English.

**Why rule-based fails:** A rule-based agent can optimise one axis — but doing so destroys the other. "Always send when business_score is low" triggers opt-out. "Always protect user_score" flatlines engagement. The Pareto-optimal path requires context-sensitive trade-off reasoning that changes every step.

**Why LLM reasoning is required:** The agent must read the `tension` field, assess which axis is more endangered, weigh the stakes of each available action, and make a nuanced judgment call — multi-objective reasoning under uncertainty that language models handle naturally.

---

### Task 4: The Firefighter

**What it is:** Each step, 5 notifications arrive simultaneously in a queue. The agent must triage them: select exactly **one to send now**, **one to schedule for later**, and **three to discard**. Urgency is embedded entirely in the description text — not in any numeric field.

**Why rule-based fails:** There is no urgency number to sort on. The rule-based agent cannot distinguish *"Password expires in 2 hours"* (critical, time-sensitive) from *"You might enjoy these articles"* (evergreen, low-priority) — because that distinction lives in the description string.

**Why LLM reasoning is required:** The agent must read each notification description and apply real-world knowledge to judge urgency — that an expiring password outranks a flash sale, that a security alert outranks a social tag. This is common-sense natural language understanding.

---

### Task 5: The Sommelier

**What it is:** One user, fixed preferences — but `current_context` rotates every 3 steps: gym, work meeting, driving, dinner, watching a movie. The optimal notification type and timing depends entirely on reading the context description.

**Why rule-based fails:** The rule-based agent reads `social_affinity: high` and sends social content. It cannot see the `current_context` field as relevant because context is expressed in language. The moment the user enters a meeting, the preference profile actively misleads the rule-based agent.

**Why LLM reasoning is required:** The agent must read *"User is in a work meeting. Phone likely face-down. High cost of interruption."* — and override the preference profile entirely based on situational context.

---

## Score Gap Summary

| Task | Score | Result |
| :--- | :--- | :--- |
| **Archivist** | `1.0000` | PASS |
| **Scheduler** | `0.8500` | PASS |
| **Negotiator** | `0.6962` | PASS |
| **Firefighter** | `1.0000` | PASS |
| **Sommelier** | `0.5700` | PASS |
| **OVERALL** | **0.8232** | **5/5 PASS** |

*Scores from offline `env.grade()` evaluation. Rule-based agent uses the same action loop with the LLM replaced by a deterministic policy that reads only numeric fields.*

---

## Setup & Execution

### Prerequisites

```bash
pip install -r server/requirements.txt
```

Set your HuggingFace token as an environment variable (required):

```bash
# Windows
set HF_TOKEN=your_token_here

# macOS / Linux
export HF_TOKEN=your_token_here
```

Optionally override the model and server URL:

```bash
export API_BASE_URL=http://localhost:7860          # default
export MODEL_NAME=meta-llama/Meta-Llama-3.1-8B-Instruct  # default
```

### Running the Server

```bash
# From the project root
uvicorn server.app:app --host 0.0.0.0 --port 7860

# Health check
curl http://localhost:7860/health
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
============================================================
[START] task=archivist  model=meta-llama/Meta-Llama-3.1-8B-Instruct
============================================================
  [STEP 01] act=send | reward=+1.50 | done=False
  [STEP 02] act=skip | reward=+0.10 | done=False
  ...
[END] task=archivist steps=20 total=+18.40 score=0.6840 (PASS)

============================================================
[SUMMARY]
============================================================
  task=archivist    score=0.6840
  task=scheduler    score=0.5920
  task=negotiator   score=0.6110
  task=firefighter  score=0.7230
  task=sommelier    score=0.6450

[OVERALL] passed=5/5
============================================================
```

### Docker

```bash
docker build -t notification-optimizer .
docker run -e HF_TOKEN=$HF_TOKEN -p 7860:7860 notification-optimizer
```

### Offline Grading (Judges)

The `NotificationEnvironment` exposes a standard `env.grade()` method compatible with the OpenEnv judging framework:

```python
from server.my_environment import NotificationEnvironment

env = NotificationEnvironment()
env.reset(options={"task": "firefighter"})
# ... run episode ...
result = env.grade()
print(result)  # {"score": 0.72, "breakdown": {...}}
```

---

## Repository Structure

```
notification_optimizer/
├── server/
│   ├── app.py               # FastAPI OpenEnv server, create_app() setup
│   ├── my_environment.py    # NotificationEnvironment + singleton state pattern
│   ├── simulator.py         # 5 task simulators (Archivist, Scheduler, ...)
│   ├── grader.py            # grade_*() functions for all 5 tasks
│   ├── persona_engine.py    # 5 user personas with behavioral profiles
│   ├── fatigue_engine.py    # Per-content-type fatigue tracking
│   ├── behavior_engine.py   # Stochastic outcome simulation
│   └── requirements.txt
├── models.py                # Pydantic action/observation schemas
├── openenv.yaml             # Task definitions, metadata, reward thresholds
├── inference.py             # Async LLM agent (HuggingFace Serverless API)
├── llm_agent.py             # Chain-of-Thought agent using Anthropic Claude
├── Dockerfile
└── README.md
```

---

## Team

**Team Praxis** — Meta PyTorch OpenEnv Hackathon 2025

HuggingFace Space: `https://huggingface.co/spaces/shanx0545/notification-optimizer`
## Simulator regression checks

Run without an LLM, account, OpenEnv installation or network service:

```sh
python -m unittest discover -s tests -v
```

These tests cover terminal opt-out at zero user score, context-transition grading, unique queue IDs and repeated discard IDs. Sommelier step observations now include `evaluated_context`, identifying the context the action was evaluated against; `current_context` still describes the next action's state. Historical observations without the new field retain the grader's earlier fallback.

This checkpoint does not validate the OpenEnv HTTP server, paid inference providers, trained-policy quality or concurrent sessions. The global episode state and SDK compatibility need separate integration review before concurrent use. Package imports now expose the implemented NotificationAction/NotificationObservation schemas rather than an absent template client. Installed `server` entry points and source-tree imports both work with OpenEnv 0.3.

### OpenEnv 0.3 contract checkpoint

After `pip install -e .`, run the same unittest command to include SDK and HTTP tests. The wrapper now sets the SDK’s `reward` as well as the compatibility `last_reward` field; previously real simulation rewards were omitted from the SDK response. Reset/state and repeated terminal steps return zero immediate reward without losing cumulative reward. Local FastAPI TestClient verifies the serialized nonzero reward, and package imports use valid relative paths. OpenEnv is bounded to the verified 0.3 API series. No LLM, paid API or external account was used. The legacy REST wrapper deliberately retains one process-global episode because the verified SDK constructs a fresh wrapper per REST request; concurrent independent episodes remain unsupported.

"""
inference.py - Baseline demonstration script for Notification Optimizer.

Runs a rule-based agent across all 5 tasks and prints scores.
No API key required - uses deterministic rule-based policy.

Usage:
    python inference.py
    python inference.py --url https://YOUR_HF_SPACE.hf.space
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "server"))

# ── Try HTTP mode (deployed) first, fall back to local mode ──────────────────
def run_local(tasks: list) -> dict:
    """Run inference directly against local environment (no server needed)."""
    from server.my_environment import NotificationEnvironment
    from llm_agent import rule_based_policy

    results = {}
    for task_id in tasks:
        env = NotificationEnvironment()
        obs = env.reset(task=task_id)
        done = False
        step = 0

        while not done:
            obs_dict = obs.dict()
            action, reasoning = rule_based_policy(obs_dict)
            obs = env.step(action)
            done = obs.done
            step += 1

        grade = env.grade()
        results[task_id] = {
            "score":              grade["score"],
            "cumulative_reward":  grade.get("breakdown", {}).get("cumulative_reward", 0),
            "steps":              step,
            "breakdown":          grade.get("breakdown", {}),
        }

    return results


def run_http(base_url: str, tasks: list) -> dict:
    """Run inference against a deployed HTTP server."""
    try:
        import httpx
    except ImportError:
        print("httpx not installed. Run: pip install httpx")
        sys.exit(1)

    base_url = base_url.rstrip("/")
    results = {}

    from llm_agent import rule_based_policy

    with httpx.Client(timeout=30.0) as client:
        # Health check
        resp = client.get(f"{base_url}/health")
        if resp.status_code != 200:
            print(f"[ERROR] Server not healthy: {resp.status_code}")
            sys.exit(1)
        print(f"[OK] Server healthy at {base_url}\n")

        for task_id in tasks:
            # Reset
            resp = client.post(
                f"{base_url}/reset",
                json={"task": task_id}
            )
            if resp.status_code != 200:
                print(f"[ERROR] Reset failed for task '{task_id}': {resp.text}")
                continue

            obs = resp.json()["observation"]
            done = False
            step = 0

            while not done:
                action, _ = rule_based_policy(obs)
                action_dict = {
                    "decision":             action.decision,
                    "notification_type":    action.notification_type,
                    "urgency":              action.urgency,
                    "schedule_delay_mins":  action.schedule_delay_mins,
                }
                resp = client.post(f"{base_url}/step", json=action_dict)
                if resp.status_code != 200:
                    print(f"[ERROR] Step failed: {resp.text}")
                    break

                data = resp.json()
                obs  = data["observation"]
                done = data.get("done", False)
                step += 1

            # Grade
            resp = client.get(f"{base_url}/grader")
            grade = resp.json()
            results[task_id] = {
                "score":             grade["score"],
                "cumulative_reward": grade.get("breakdown", {}).get("cumulative_reward", 0),
                "steps":             step,
                "breakdown":         grade.get("breakdown", {}),
            }

    return results


def print_results(results: dict):
    """Print a clean results table."""
    print("\n" + "="*60)
    print("  NOTIFICATION OPTIMIZER — INFERENCE RESULTS")
    print("="*60)
    print(f"  {'Task':<15} {'Score':>8} {'Reward':>10} {'Steps':>7}")
    print("  " + "-"*44)

    for task_id, r in results.items():
        score  = r["score"]
        reward = r["cumulative_reward"]
        steps  = r["steps"]
        bar    = "█" * int(score * 20)
        print(f"  {task_id:<15} {score:>8.4f} {reward:>10.3f} {steps:>7}")
        print(f"  {'':15} [{bar:<20}] {score*100:.1f}%")

    print("="*60)
    avg = sum(r["score"] for r in results.values()) / len(results)
    print(f"  Average Score: {avg:.4f}")
    print("="*60)

    # Validate all scores in [0.0, 1.0]
    all_valid = all(0.0 <= r["score"] <= 1.0 for r in results.values())
    print(f"\n  Score range check [0.0, 1.0]: {'PASS' if all_valid else 'FAIL'}")
    print(f"  Tasks completed: {len(results)}/5")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Run baseline inference on Notification Optimizer environment"
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Base URL of deployed server (e.g. https://your-space.hf.space). "
             "If not provided, runs locally."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["easy", "medium", "hard", "night_shift", "deal_chaser"],
        help="Tasks to run (default: all 5)"
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of runs per task (default: 1)"
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  NOTIFICATION OPTIMIZER — BASELINE INFERENCE")
    print("="*60)
    print(f"  Mode:  {'HTTP → ' + args.url if args.url else 'Local (no server needed)'}")
    print(f"  Tasks: {args.tasks}")
    print(f"  Agent: Rule-based policy (deterministic)")
    print("="*60 + "\n")

    all_results = {}

    for run in range(args.runs):
        if args.runs > 1:
            print(f"\n--- Run {run+1}/{args.runs} ---")

        if args.url:
            results = run_http(args.url, args.tasks)
        else:
            results = run_local(args.tasks)

        for task_id, r in results.items():
            if task_id not in all_results:
                all_results[task_id] = []
            all_results[task_id].append(r["score"])

        print_results(results)

    # If multiple runs, print averages
    if args.runs > 1:
        print("\n" + "="*60)
        print("  AVERAGE SCORES ACROSS ALL RUNS")
        print("="*60)
        for task_id, scores in all_results.items():
            avg = sum(scores) / len(scores)
            print(f"  {task_id:<15} avg={avg:.4f}  "
                  f"min={min(scores):.4f}  max={max(scores):.4f}")
        print("="*60)


if __name__ == "__main__":
    main()
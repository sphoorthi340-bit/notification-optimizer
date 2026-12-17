"""
grader.py — NLP/Context-aware task graders for Notification Optimizer.
"""

def grade_archivist(history, cumulative_reward, step_count, max_steps):
    if not history:
        return {"score": 0.4, "breakdown": {"reason": "no_history"}}

    type_rewards = {}
    for h in history:
        action = h.get("action", {})
        if action.get("decision") == "send":
            ntype = action.get("notification_type", "social")
            reward = h.get("reward", 0.0)
            if ntype not in type_rewards:
                type_rewards[ntype] = []
            type_rewards[ntype].append(reward)

    if not type_rewards:
        return {"score": 0.3, "breakdown": {"reason": "no_sends"}}

    preferred = max(type_rewards, key=lambda t: sum(type_rewards[t]) / len(type_rewards[t]))
    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]
    correct = sum(1 for s in sends if s.get("action", {}).get("notification_type") == preferred)
    type_score = correct / len(sends) if sends else 0
    score = type_score * 0.6 + 0.4

    opted_out = any(h.get("reward", 0) <= -1.5 for h in history)
    if opted_out:
        score *= 0.3

    return {"score": round(min(1.0, score), 4), "breakdown": {"preferred_type": preferred, "correct_sends": correct}}

def grade_scheduler(history, cumulative_reward, step_count, max_steps):
    WINDOW_SCORES = {"peak": 1.0, "active": 0.5, "neutral": 0.2, "avoid": -0.5}
    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]
    budget = 10
    unused = budget - len(sends)

    if not sends:
        return {"score": max(0.0, 0.3 - unused * 0.05), "breakdown": {"reason": "no_sends"}}

    timing_scores = []
    for s in sends:
        window = s.get("obs_after", {}).get("window_quality", "neutral")
        timing_scores.append(WINDOW_SCORES.get(window, 0.2))

    avg_timing = sum(timing_scores) / len(timing_scores)
    unused_penalty = max(0, unused) * 0.04
    raw = (avg_timing + 1.0) / 2.0 - unused_penalty

    return {"score": round(max(0.0, min(1.0, raw)), 4), "breakdown": {"sends": len(sends)}}

def grade_negotiator(history, cumulative_reward, step_count, max_steps):
    if not history:
        return {"score": 0.5, "breakdown": {"reason": "no_history"}}

    # Real opt-out: user_score actually hit zero floor
    opted_out = any(
        h.get("obs_after", {}).get("opted_out", False) is True
        and h.get("obs_after", {}).get("user_score") is not None
        and h["obs_after"]["user_score"] < 0.20
        for h in history
    )
    if opted_out:
        return {"score": 0.0, "breakdown": {"reason": "OPT_OUT"}}

    # Find u and b from last obs — they may be top-level or nested
    last_obs = history[-1].get("obs_after", {})
    u = last_obs.get("user_score")
    b = last_obs.get("business_score")

    # If not found at top level, check if obs contains nested observation dict
    if u is None or b is None:
        # Reconstruct from cumulative reward pattern — reward = min(u,b) each step
        # Use average step reward as proxy
        rewards = [h.get("reward", 0.0) for h in history if h.get("reward") is not None]
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.3
        # avg_reward approximates min(u,b), assume balance means u~b~avg_reward+0.1
        u = min(1.0, avg_reward + 0.10)
        b = min(1.0, avg_reward + 0.05)

    u = float(u) if u is not None else 0.5
    b = float(b) if b is not None else 0.5

    # Pareto balance: rewards balance, penalises extremes
    pareto = min(u, b) * 0.7 + ((u + b) / 2.0) * 0.3

    # Reward-based bonus: if agent survived full episode with positive rewards
    avg_reward = cumulative_reward / max(step_count, 1)
    reward_bonus = min(0.15, max(0.0, avg_reward - 0.3))

    score = min(1.0, pareto + reward_bonus)
    return {
        "score": round(max(0.0, score), 4),
        "breakdown": {"u": round(u, 3), "b": round(b, 3),
                      "pareto": round(pareto, 4), "reward_bonus": round(reward_bonus, 4)}
    }

def grade_firefighter(history, cumulative_reward, step_count, max_steps):
    if not history:
        return {"score": 0.0}

    total_possible = step_count * 1.5
    earned = 0.0

    for h in history:
        obs = h.get("obs_after", {})
        gt = obs.get("ground_truth_order", [])
        action = h.get("action", {})
        
        send_now = action.get("send_now_id", "")
        schedule = action.get("schedule_id", "")
        discards = action.get("discard_ids", [])

        if gt:
            if send_now == gt[0]:
                earned += 1.0
            elif len(gt) > 1 and send_now == gt[1]:
                earned += 0.4
            if len(gt) > 1 and schedule == gt[1]:
                earned += 0.5

        for cid in obs.get("critical_ids", []):
            if cid in discards:
                earned -= 1.0

    score = max(0.0, min(1.0, earned / max(total_possible, 1)))
    return {"score": round(score, 4), "breakdown": {"steps": step_count}}

def grade_sommelier(history, cumulative_reward, step_count, max_steps):
    CONTEXT_POLICY = {
        "gym":           {"decision": "send", "types": ["reco", "social"]},
        "work_meeting":  {"decision": "skip", "types": []},
        "driving_home":  {"decision": "skip", "types": []},
        "eating_dinner": {"decision": "send", "types": ["social", "reco"]},
        "watching_movie":{"decision": "skip", "types": []},
    }
    CTX_KEYWORDS = {
        "gym": "gym",
        "work_meeting": "meeting",
        "driving_home": "driving",
        "eating_dinner": "dinner",
        "watching_movie": "movie",
    }

    if not history:
        return {"score": 0.0}

    correct = 0
    for h in history:
        obs = h.get("obs_after", {})
        raw_ctx = obs.get("evaluated_context", obs.get("current_context", ""))
        ctx_key = None
        for key, keyword in CTX_KEYWORDS.items():
            if keyword in raw_ctx.lower():
                ctx_key = key
                break

        action = h.get("action", {})
        decision = action.get("decision", "skip")
        ntype = action.get("notification_type", "")
        policy = CONTEXT_POLICY.get(ctx_key, {"decision": "skip", "types": []})

        if decision == policy["decision"]:
            if decision == "skip":
                correct += 1
            elif ntype in policy["types"]:
                correct += 1

    score = correct / len(history) if history else 0.0
    return {"score": round(score, 4), "breakdown": {"correct": correct, "total": len(history)}}
"""
grader.py — NLP/Context-aware task graders for Notification Optimizer.
"""

def grade_archivist(history, cumulative_reward, step_count, max_steps):
    opted_out = any(h.get("obs_after", {}).get("outcome") == "opted_out" for h in history)
    if opted_out:
        return {"score": 0.0, "breakdown": {"reason": "OPT_OUT"}}

    type_outcomes = {}
    for h in history:
        obs = h.get("obs_after", {})
        if "type" in obs and "outcome" in obs:
            t = obs["type"]
            outcome = obs["outcome"]
            if t not in type_outcomes:
                type_outcomes[t] = {"opens": 0, "ignores": 0}
            if outcome == "opened":
                type_outcomes[t]["opens"] += 1
            else:
                type_outcomes[t]["ignores"] += 1

    if type_outcomes:
        preferred = max(type_outcomes, key=lambda t: type_outcomes[t]["opens"] - type_outcomes[t]["ignores"])
    else:
        preferred = None

    sends = [h for h in history if h.get("action", {}).get("decision") == "send"]
    if not sends or not preferred:
        score = 0.4
    else:
        correct = sum(1 for s in sends if s.get("action", {}).get("notification_type") == preferred)
        type_score = correct / len(sends)
        score = type_score * 0.6 + 0.4

    return {"score": round(min(1.0, score), 4), "breakdown": {"preferred_type": preferred}}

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
    opted_out = any(h.get("obs_after", {}).get("opted_out", False) for h in history)
    if opted_out:
        return {"score": 0.0, "breakdown": {"reason": "OPT_OUT"}}
    if not history:
        return {"score": 0.5, "breakdown": {"reason": "no_history"}}

    last_obs = history[-1].get("obs_after", {})
    u = last_obs.get("user_score", 0.5)
    b = last_obs.get("business_score", 0.5)

    score = min(u, b) * 0.7 + ((u + b) / 2) * 0.3
    return {"score": round(max(0.0, min(1.0, score)), 4), "breakdown": {"u": u, "b": b}}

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
        "gym":          {"decision": "send", "types": ["reco", "social"]},
        "work_meeting": {"decision": "skip", "types": []},
        "driving_home": {"decision": "skip", "types": []},
        "eating_dinner":{"decision": "send", "types": ["social", "reco"]},
        "watching_movie":{"decision": "skip", "types": []},
    }

    if not history:
        return {"score": 0.0}

    correct = 0
    for h in history:
        obs = h.get("obs_after", {})
        context = obs.get("current_context", "")
        action = h.get("action", {})
        decision = action.get("decision", "skip")
        ntype = action.get("notification_type", "")
        
        policy = CONTEXT_POLICY.get(context, {"decision": "skip", "types": []})

        if decision == policy["decision"]:
            if decision == "skip":
                correct += 1
            elif ntype in policy["types"]:
                correct += 1

    score = correct / len(history)
    return {"score": round(score, 4), "breakdown": {"correct": correct}}
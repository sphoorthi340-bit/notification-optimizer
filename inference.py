import json
import re
import time
from openai import OpenAI

client = OpenAI(api_key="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")

def fallback(obs_dict, task_name):
    context = obs_dict.get("context", "").lower()

    if "meeting" in context or "sleeping" in context:
        return {
            "decision": "skip",
            "notification_type": "system",
            "urgency": "low",
            "reasoning": "User busy → skip notification"
        }

    if "driving" in context:
        return {
            "decision": "send",
            "notification_type": "system",
            "urgency": "low",
            "reasoning": "Driving → only system allowed"
        }

    if "gym" in context:
        return {
            "decision": "send",
            "notification_type": "reco",
            "urgency": "medium",
            "reasoning": "Gym context - send reco"
        }

    if "walking" in context:
        reason = "User is active → safe to send notification"
    elif "relaxing" in context:
        reason = "User is relaxed → low interruption risk"
    else:
        reason = "Context suitable for notification"

    return {
        "decision": "send",
        "notification_type": "social",
        "urgency": "low",
        "reasoning": reason
    }


def llm_decide(obs_dict, task_name):
    prompt = f"""
You are a notification decision agent.

Observation:
{json.dumps(obs_dict, indent=2)}

Task: {task_name}

STRICT RULES:
- meeting → skip
- sleeping → skip
- driving → only system or skip
- gym → reco

Return ONLY JSON:
{{
  "decision": "send" or "skip",
  "notification_type": "social" | "promo" | "system" | "reco",
  "urgency": "low" | "medium" | "high",
  "reasoning": "short reason"
}}
"""

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="meta-llama/llama-3.1-8b-instruct",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.1,
            )

            text = response.choices[0].message.content

            # 🔥 Extract JSON safely
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                data = json.loads(match.group())

                # ✅ VALIDATION FIXES
                if data.get("decision") not in ["send", "skip"]:
                    data["decision"] = "skip"

                if data.get("notification_type") not in ["social", "promo", "system", "reco"]:
                    data["notification_type"] = "system"

                if data.get("urgency") not in ["low", "medium", "high"]:
                    data["urgency"] = "low"

                # 🔥 RULE ENFORCEMENT (VERY IMPORTANT)
                context = obs_dict.get("context", "").lower()

                if "meeting" in context or "sleeping" in context:
                    data = {
                        "decision": "skip",
                        "notification_type": "system",
                        "urgency": "low",
                        "reasoning": "Busy → skip"
                    }

                elif "driving" in context:
                    data["notification_type"] = "system"

                elif "gym" in context:
                    data["notification_type"] = "reco"

                return data

        except Exception as e:
            if "429" in str(e):
                time.sleep(3)
            else:
                continue

    # fallback if everything fails
    return fallback(obs_dict, task_name)


# 🔥 TEST SIMULATION
if __name__ == "__main__":
    print("[START] Running test simulation...\n")

    test_data = [
        {"context": "walking"},
        {"context": "meeting"},
        {"context": "driving"},
        {"context": "relaxing"},
        {"context": "sleeping"}
    ]

    for i, obs in enumerate(test_data, 1):
        action = llm_decide(obs, "Send notification")
        print(f"[STEP {i}] action={action}")

    print("\n[END] Simulation complete")
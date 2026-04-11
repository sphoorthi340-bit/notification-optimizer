import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'server')

from llm_agent import rule_based_policy

obs = {
    'persona_type': 'power_user',
    'hour_of_day': 9,
    'global_fatigue': 0.1,
    'activity_level': 'active',
    'consecutive_ignores': 0,
    'notifs_sent_1h': 0,
    'notifs_sent_24h': 2,
    'opt_out_risk_score': 0.05,
    'fatigue_social': 0.02,
    'fatigue_promo': 0.05,
    'fatigue_system': 0.03,
    'fatigue_reco': 0.02,
    'app_session_active': False,
    'content_freshness_score': 0.8,
    'pending_content_types': ['social', 'promo', 'system', 'reco']
}

action, reasoning = rule_based_policy(obs)

# ── Real checks with assert ───────────────────────────────────────────
errors = []

# Check 1: decision must be one of these three values
if action.decision not in ('send', 'skip', 'schedule'):
    errors.append(f"FAIL: decision='{action.decision}' is invalid")
else:
    print(f"  PASS: decision='{action.decision}' is valid")

# Check 2: notification type must be valid
if action.notification_type not in ('social', 'promo', 'system', 'reco'):
    errors.append(f"FAIL: notification_type='{action.notification_type}' is invalid")
else:
    print(f"  PASS: notification_type='{action.notification_type}' is valid")

# Check 3: urgency must be valid
if action.urgency not in ('silent', 'low', 'medium', 'high'):
    errors.append(f"FAIL: urgency='{action.urgency}' is invalid")
else:
    print(f"  PASS: urgency='{action.urgency}' is valid")

# Check 4: reasoning must not be empty
if not reasoning or len(reasoning) == 0:
    errors.append("FAIL: reasoning is empty")
else:
    print(f"  PASS: reasoning returned: '{reasoning}'")

# Check 5: power_user at 9AM with low fatigue should SEND, not skip
if action.decision == 'skip':
    errors.append("FAIL: power_user at 9AM with fatigue=0.1 should send, not skip")
else:
    print(f"  PASS: correctly decided to '{action.decision}' (not skip)")

# ── Final result ──────────────────────────────────────────────────────
print()
if errors:
    print("FAILED — issues found:")
    for e in errors:
        print(" ", e)
    sys.exit(1)        # exits with error code — CI systems detect this
else:
    print("ALL CHECKS PASSED")
    sys.exit(0)        # exits cleanly
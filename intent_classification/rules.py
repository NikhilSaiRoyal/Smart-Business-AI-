import re

RULES = {
    "greeting": [
        r"\b(hi|hello|hey|good morning|good evening)\b"
    ],
    "goodbye": [
        r"\b(bye|goodbye|see you|talk later)\b"
    ],
    "complaint": [
        r"\b(hate|worst|bad|poor|terrible)\b"
    ],
    "positive_feedback": [
        r"\b(love|great|awesome|excellent)\b"
    ],
    "subscription_cancel": [
        r"\b(cancel|unsubscribe|stop plan|end service)\b"
    ],
    "account_issue": [
        r"\b(login|password|account locked|reset)\b"
    ],
    "human_handoff": [
        r"\b(agent|human|support person|representative)\b"
    ],
    "product_info": [
        r"\b(product|features|details|pricing|plan|service)\b"
    ],
}

def rule_based_intent(text: str):
    text = text.lower()
    for intent, patterns in RULES.items():
        for pattern in patterns:
            if re.search(pattern, text):
                return intent
    return None

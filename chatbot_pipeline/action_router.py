def route_action(intent, sentiment):
    if intent == "complaint" and sentiment == "negative":
        return "create_support_ticket_and_alert_manager"

    if intent == "human_handoff":
        return "assign_live_agent"

    if intent == "product_info":
        return "fetch_product_faq_response"

    if intent == "greeting":
        return "send_welcome_message"

    if intent == "goodbye":
        return "send_farewell_message"

    return "log_for_review"

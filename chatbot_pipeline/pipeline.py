from Intelligence.intent_classification.predict import predict_intent
from Intelligence.sentiment_analysis.predict import predict_sentiment
from Intelligence.churn_prediction.predict import predict_churn


def process_input(user_input, context):
    intent = predict_intent(user_input)
    sentiment = predict_sentiment(user_input)

    churn = None
    if intent == "cancel_subscription":
        churn = predict_churn(context)

    # 🔍 DEBUG OUTPUTS
    print("\n--- MODEL OUTPUTS ---")
    print("Intent Prediction      :", intent)
    print("Sentiment Prediction   :", sentiment)
    if churn:
        print("Churn Prediction       :", churn)
    print("----------------------\n")

    # Business logic
    if intent == "cancel_subscription":
        return "I'm sorry to hear that. A support agent will contact you shortly."

    if sentiment["sentiment"] == "negative":
        return "I understand your concern. Let me help you with that."

    return "How can I assist you today?"

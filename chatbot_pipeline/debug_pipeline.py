from intent_classification.predict import predict_intent
from sentiment_analysis.sentiment import analyze_sentiment
from pipelines.action_router import route_action


def process_user_message(text: str):
    intent_result = predict_intent(text)
    sentiment_result = analyze_sentiment(text)

    action = route_action(
        intent=intent_result["intent"],
        sentiment=sentiment_result["sentiment"]
    )

    return {
        "text": text,
        "intent": intent_result,
        "sentiment": sentiment_result,
        "action": action
    }


if __name__ == "__main__":
    while True:
        msg = input("User: ")
        print(process_user_message(msg))

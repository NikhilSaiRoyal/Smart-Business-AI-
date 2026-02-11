from transformers import pipeline

# Load sentiment pipeline ONCE
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)


def predict_sentiment(text: str):
    result = sentiment_pipeline(text)[0]

    return {
        "sentiment": result["label"].lower(),  # POSITIVE / NEGATIVE
        "confidence": round(float(result["score"]), 3)
    }

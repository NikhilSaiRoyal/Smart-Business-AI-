import random


def predict_churn(context):
    probability = random.uniform(0, 1)

    return {
        "churn_probability": round(probability, 2),
        "risk": "high" if probability > 0.6 else "low"
    }

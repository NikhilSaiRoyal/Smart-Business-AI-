import json
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

MODEL_NAME = "distilbert-base-uncased"
CONFIDENCE_THRESHOLD = 0.6

tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

with open(__file__.replace("predict.py", "intents.json")) as f:
    intents = json.load(f)


def predict_intent(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)

    score = probs.max().item()
    return "cancel_subscription" if score > CONFIDENCE_THRESHOLD else "general_query"
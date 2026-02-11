"""
Sentiment Analysis Model
------------------------
Lightweight sentiment model abstraction.
This can later be replaced by ML / Transformer models
without changing the pipeline.
"""

class SentimentModel:
    def __init__(self):
        # Keyword-based baseline (stable & fast)
        self.negative_words = {
            "hate", "bad", "worst", "angry", "terrible",
            "poor", "disappointed", "issue", "problem",
            "refund", "cancel", "complaint"
        }

        self.positive_words = {
            "love", "good", "great", "excellent", "happy",
            "awesome", "satisfied", "perfect", "thanks"
        }

    def predict(self, text: str):
        """
        Predict sentiment for input text
        """
        text = text.lower()

        neg_score = sum(word in text for word in self.negative_words)
        pos_score = sum(word in text for word in self.positive_words)

        if neg_score > pos_score:
            return "negative", 0.85
        elif pos_score > neg_score:
            return "positive", 0.85
        else:
            return "neutral", 0.60

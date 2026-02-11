print(">>> train.py execution started <<<")

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.preprocessing import LabelEncoder
from torch.optim import AdamW

MODEL_NAME = "distilbert-base-uncased"
EPOCHS = 3
BATCH_SIZE = 4
LR = 2e-5


class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def main():
    print("Loading data...")
    df = pd.read_csv("train_data.csv")

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(df["intent"])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_encoder.classes_)
    )

    dataset = IntentDataset(df["text"].tolist(), labels, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=LR)

    model.train()
    print("Starting training...")

    for epoch in range(EPOCHS):
        total_loss = 0
        for batch in loader:
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1} loss: {total_loss:.4f}")

    print("Saving model...")
    model.save_pretrained("./intent_model")
    tokenizer.save_pretrained("./intent_model")

    pd.Series(label_encoder.classes_).to_csv(
        "./intent_model/labels.csv",
        index=False
    )

    print(">>> Intent model trained and saved successfully <<<")


if __name__ == "__main__":
    main()

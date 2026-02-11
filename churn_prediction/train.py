import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from preprocess import preprocess_data

print("Loading churn data...")
df = pd.read_csv("sample_data.csv")

X, y = preprocess_data(df)

print("Training churn model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

model.fit(X, y)

with open("churn_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Churn model trained and saved successfully")

import pandas as pd


def preprocess_data(df):
    X = df.drop(columns=["churn"], errors="ignore")
    y = df["churn"] if "churn" in df else None
    return X, y

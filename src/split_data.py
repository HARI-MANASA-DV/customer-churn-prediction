
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "cleaned_churn_data.csv"

df = pd.read_csv(DATA_PATH)

df = df.drop(columns=["customerID"])

df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_data = X_train.copy()
train_data["Churn"] = y_train

test_data = X_test.copy()
test_data["Churn"] = y_test

train_data.to_csv(BASE_DIR / "data" / "train.csv", index=False)
test_data.to_csv(BASE_DIR / "data" / "test.csv", index=False)

print("Training data shape:", train_data.shape)
print("Testing data shape:", test_data.shape)

print("\nTraining target distribution:")
print(train_data["Churn"].value_counts())

print("\nTesting target distribution:")
print(test_data["Churn"].value_counts())

print("\nTraining and testing datasets saved successfully.")

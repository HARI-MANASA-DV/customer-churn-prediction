
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

train_data = pd.read_csv(DATA_DIR / "train.csv")
test_data = pd.read_csv(DATA_DIR / "test.csv")

X = train_data.drop(columns=["Churn"])
y = train_data["Churn"]

X_test = test_data.drop(columns=["Churn"])
y_test = test_data["Churn"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

validation_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

validation_model.fit(X_train, y_train)

val_probabilities = validation_model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.20, 0.61, 0.01)
threshold_results = []

for threshold in thresholds:
    predictions = (val_probabilities >= threshold).astype(int)

    threshold_results.append({
        "threshold": threshold,
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1_score": f1_score(y_val, predictions, zero_division=0)
    })

threshold_df = pd.DataFrame(threshold_results)

best_result = threshold_df.loc[threshold_df["f1_score"].idxmax()]
best_threshold = float(best_result["threshold"])

print("Best threshold:", round(best_threshold, 2))
print("Validation precision:", round(best_result["precision"], 4))
print("Validation recall:", round(best_result["recall"], 4))
print("Validation F1 score:", round(best_result["f1_score"], 4))

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

final_model.fit(X, y)

test_probabilities = final_model.predict_proba(X_test)[:, 1]

baseline_predictions = (test_probabilities >= 0.50).astype(int)
tuned_predictions = (test_probabilities >= best_threshold).astype(int)

print("\nTest results using threshold 0.50:")
print("Accuracy:", round(accuracy_score(y_test, baseline_predictions), 4))
print("Precision:", round(precision_score(y_test, baseline_predictions), 4))
print("Recall:", round(recall_score(y_test, baseline_predictions), 4))
print("F1 score:", round(f1_score(y_test, baseline_predictions), 4))

print("\nTest results using tuned threshold:")
print("Accuracy:", round(accuracy_score(y_test, tuned_predictions), 4))
print("Precision:", round(precision_score(y_test, tuned_predictions), 4))
print("Recall:", round(recall_score(y_test, tuned_predictions), 4))
print("F1 score:", round(f1_score(y_test, tuned_predictions), 4))
print("ROC AUC:", round(roc_auc_score(y_test, test_probabilities), 4))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, tuned_predictions))

print("\nClassification report:")
print(classification_report(y_test, tuned_predictions))

joblib.dump(final_model, MODEL_DIR / "logistic_regression_tuned.pkl")

with open(MODEL_DIR / "decision_threshold.json", "w") as file:
    json.dump({"threshold": best_threshold}, file, indent=4)

print("\nTuned model and threshold saved successfully.")

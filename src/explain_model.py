from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "visualizations"

OUTPUT_DIR.mkdir(exist_ok=True)

train_data = pd.read_csv(DATA_DIR / "train.csv")

X_train = train_data.drop(columns=["Churn"])

model = joblib.load(MODEL_DIR / "logistic_regression_tuned.pkl")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(X_train)

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

background = X_transformed[:100]
sample_data = X_transformed[:500]

explainer = shap.LinearExplainer(classifier, background)
shap_values = explainer(sample_data)

plt.figure()

shap.summary_plot(
    shap_values,
    sample_data,
    feature_names=feature_names,
    max_display=15,
    show=False
)

plt.savefig(
    OUTPUT_DIR / "shap_summary.png",
    bbox_inches="tight"
)

plt.close()

plt.figure()

shap.summary_plot(
    shap_values,
    sample_data,
    feature_names=feature_names,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    bbox_inches="tight"
)

plt.close()

print("SHAP analysis completed.")
print("Feature names:", len(feature_names))
print("SHAP summary shape:", shap_values.values.shape)
print("Visualizations saved in:", OUTPUT_DIR)
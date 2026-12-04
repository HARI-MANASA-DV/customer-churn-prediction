
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "cleaned_churn_data.csv"
OUTPUT_DIR = BASE_DIR / "visualizations"

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Churn distribution:")
print(df["Churn"].value_counts())

print("\nChurn percentages:")
print(df["Churn"].value_counts(normalize=True) * 100)

print("\nAverage tenure by churn:")
print(df.groupby("Churn")["tenure"].mean())

print("\nChurn distribution by contract:")
print(pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100)

sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig(OUTPUT_DIR / "churn_distribution.png", bbox_inches="tight")
plt.show()
plt.close()

sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Customer Tenure by Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.savefig(OUTPUT_DIR / "tenure_by_churn.png", bbox_inches="tight")
plt.show()
plt.close()

sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)
plt.savefig(OUTPUT_DIR / "churn_by_contract.png", bbox_inches="tight")
plt.show()
plt.close()

print("\nEDA completed. Visualizations saved in:", OUTPUT_DIR)


from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_churn_data.csv"

df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop_duplicates()

df["SeniorCitizen"] = df["SeniorCitizen"].astype("int64")

df.to_csv(OUTPUT_PATH, index=False)

print("Cleaned dataset shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nData types after cleaning:")
print(df.dtypes)

print("\nCleaned dataset saved to:", OUTPUT_PATH)

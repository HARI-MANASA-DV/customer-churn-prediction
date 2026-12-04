
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

missing_rows = df[df["TotalCharges"].isnull()]

print("Customers with missing TotalCharges:")
print(missing_rows[
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
])

print("\nNumber of missing values:", df["TotalCharges"].isnull().sum())

print("\nTenure of customers with missing TotalCharges:")
print(missing_rows["tenure"].value_counts())

print("\nDuplicate records:", df.duplicated().sum())

print("\nNumeric column data types:")
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].dtypes)

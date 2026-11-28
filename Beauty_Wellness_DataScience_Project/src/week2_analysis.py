import pandas as pd
from pathlib import Path

# Load dataset
path = Path(__file__).resolve().parent.parent
df = pd.read_csv(path / "data" / "product_info.csv")

# Display first 5 records
print("First 5 Records:")
print(df.head())

# Dataset size
print("\nRows and Columns:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())
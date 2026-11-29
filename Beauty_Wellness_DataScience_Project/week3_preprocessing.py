src/week3_preprocessing
import pandas as pd
from pathlib import Path

# Load dataset
base_dir = Path(__file__).resolve().parent.parent
df = pd.read_csv(base_dir / "data" / "product_info.csv")

print("Dataset Loaded Successfully")

# Dataset size
print("\nDataset Shape:")
print(df.shape)

# First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Handle missing ratings
df["rating_missing"] = df["rating"].isna()
df["rating"] = df["rating"].fillna(
    df["rating"].median()
)

# Handle missing reviews
df["reviews_missing"] = df["reviews"].isna()
df["reviews"] = df["reviews"].fillna(
    df["reviews"].median()
)

# Handle missing text values
df["size"] = df["size"].fillna("Unknown")

df["variation_type"] = df["variation_type"].fillna("Unknown")

df["variation_value"] = df["variation_value"].fillna("Unknown")

print("\nData Cleaning Completed")

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nRemaining Duplicate Rows:")
print(df.duplicated().sum())

# Handle remaining missing text values
text_columns = [
    "variation_desc",
    "ingredients",
    "highlights",
    "secondary_category",
    "tertiary_category"
]

for col in text_columns:
    df[col] = df[col].fillna("Unknown")

# Standardize text formats
df["product_name"] = df["product_name"].str.strip()
df["brand_name"] = df["brand_name"].str.strip()
df["primary_category"] = df["primary_category"].str.strip()

# Record missing sale prices
df["sale_price_missing"] = df["sale_price_usd"].isna()

# Calculate effective product price
df["effective_price"] = df["sale_price_usd"].fillna(
    df["price_usd"]
)

print("\nData Standardization Completed")

# Outlier detection using IQR
Q1 = df["price_usd"].quantile(0.25)
Q3 = df["price_usd"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

df["price_outlier"] = (
    (df["price_usd"] < lower_limit) |
    (df["price_usd"] > upper_limit)
)

print("\nOutlier Detection Completed")
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)
print("Total Price Outliers:", df["price_outlier"].sum())

# Data Normalization using Min-Max method

numeric_columns = [
    "price_usd",
    "rating",
    "reviews",
    "loves_count"
]

for col in numeric_columns:
    min_value = df[col].min()
    max_value = df[col].max()

    if max_value != min_value:
        df[col + "_normalized"] = (
            (df[col] - min_value) /
            (max_value - min_value)
        )
    else:
        df[col + "_normalized"] = 0.0

print("\nNormalization Completed")

print(df[
    ["price_usd", "price_usd_normalized"]
].head())

# Save cleaned dataset

output_dir = base_dir / "outputs"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "cleaned_product_info.csv"

df.to_csv(output_file, index=False)

print("\nCleaned Dataset Saved Successfully")
print("File:", output_file)

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nFinal Duplicate Rows:")
print(df.duplicated().sum())

print("\nWeek 3 Preprocessing Completed!")

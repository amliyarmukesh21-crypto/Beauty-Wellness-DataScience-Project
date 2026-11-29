
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load cleaned dataset
base_dir = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    base_dir / "outputs" / "cleaned_product_info.csv"
)

print("Week 4 Dataset Loaded Successfully!")

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Statistical Analysis
print("\nStatistical Summary:")
print(df.describe())

# Category Analysis
print("\nProducts by Category:")
print(df["primary_category"].value_counts())

# Average Price
print("\nAverage Product Price:")
print(df["price_usd"].mean())

# Average Rating
print("\nAverage Product Rating:")
print(df["rating"].mean())

print("\nStatistical Analysis Completed!")

# Data Visualization

output_dir = base_dir / "outputs"

# 1. Product Price Distribution
plt.figure(figsize=(10, 6))
plt.hist(df["price_usd"], bins=40, color="skyblue")
plt.title("Product Price Distribution")
plt.xlabel("Price (USD)")
plt.ylabel("Number of Products")
plt.tight_layout()
plt.savefig(output_dir / "week4_price_distribution.png")
plt.close()

# 2. Products by Category
plt.figure(figsize=(12, 6))
df["primary_category"].value_counts().plot(
    kind="bar", color="purple"
)
plt.title("Products by Category")
plt.xlabel("Category")
plt.ylabel("Number of Products")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "week4_category_analysis.png")
plt.close()

# 3. Rating Distribution
plt.figure(figsize=(10, 6))
plt.hist(df["rating"], bins=20, color="green")
plt.title("Product Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Products")
plt.tight_layout()
plt.savefig(output_dir / "week4_rating_distribution.png")
plt.close()

# 4. Price vs Rating
plt.figure(figsize=(10, 6))
plt.scatter(df["price_usd"], df["rating"], alpha=0.4)
plt.title("Price vs Rating")
plt.xlabel("Price (USD)")
plt.ylabel("Rating")
plt.tight_layout()
plt.savefig(output_dir / "week4_price_vs_rating.png")
plt.close()

print("\nData Visualization Completed!")
print("All 4 Graphs Saved Successfully!")

# Correlation Analysis

columns = [
    "price_usd",
    "rating",
    "reviews",
    "loves_count"
]

correlation = df[columns].corr()

print("\nCorrelation Matrix:")
print(correlation)

# Correlation Heatmap
plt.figure(figsize=(8, 6))
plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()

plt.xticks(range(len(columns)), columns, rotation=45)
plt.yticks(range(len(columns)), columns)

for i in range(len(columns)):
    for j in range(len(columns)):
        plt.text(j, i, round(correlation.iloc[i, j], 2),
                 ha="center", va="center")

plt.title("Product Correlation Heatmap")
plt.tight_layout()

plt.savefig(output_dir / "week4_correlation_heatmap.png")
plt.close()

print("\nCorrelation Analysis Completed!")
print("Heatmap Saved Successfully!")

# Feature Engineering

import numpy as np

# 1. Popularity Score
df["popularity_score"] = (
    df["reviews_normalized"] +
    df["loves_count_normalized"]
) / 2

# 2. Price Category
df["price_category"] = pd.cut(
    df["price_usd"],
    bins=[-np.inf, 25, 75, np.inf],
    labels=["Budget", "Medium", "Premium"]
)

# 3. Rating and Popularity Interaction
df["engagement_score"] = (
    df["rating_normalized"] *
    df["popularity_score"]
)

# 4. Value for Money
df["value_for_money"] = (
    df["rating"] / (df["price_usd"] + 1)
)

# 5. Log Transformation
df["log_reviews"] = np.log1p(df["reviews"])
df["log_loves_count"] = np.log1p(df["loves_count"])

# 6. Category Encoding
df = pd.get_dummies(
    df,
    columns=["primary_category"],
    prefix="category",
    dtype=int
)

print("\nFeature Engineering Completed!")

print("\nNew Features:")
print(df[[
    "popularity_score",
    "price_category",
    "engagement_score",
    "value_for_money",
    "log_reviews",
    "log_loves_count"
]].head())

print("\nDataset Shape After Feature Engineering:")
print(df.shape)

# Save Final Feature Engineered Dataset

from pathlib import Path

output_dir = Path(__file__).resolve().parent.parent / "outputs"
output_dir.mkdir(exist_ok=True)

df.to_csv(
    output_dir / "week4_feature_engineered.csv",
    index=False
)

print("\nFinal Dataset Saved Successfully!")
print("Final Dataset Shape:", df.shape)
print("Week 4 Task Completed!")

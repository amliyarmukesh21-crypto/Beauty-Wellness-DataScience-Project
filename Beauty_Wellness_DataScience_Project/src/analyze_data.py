"""Basic exploratory analysis for the demo product catalogue."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "beauty_wellness_products_demo.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
print("\n--- Dataset shape ---")
print(df.shape)
print("\n--- First five rows ---")
print(df.head().to_string(index=False))
print("\n--- Missing values ---")
print(df.isna().sum().to_string())
print("\n--- Duplicate product IDs ---")
print(df["product_id"].duplicated().sum())
print("\n--- Products by category ---")
print(df["category"].value_counts().to_string())
print("\n--- Numeric summary ---")
print(df[["price_inr", "rating"]].describe().round(2).to_string())

ax = df["category"].value_counts().plot(kind="bar", rot=25)
ax.set_title("Number of Demo Products by Category")
ax.set_xlabel("Category")
ax.set_ylabel("Product count")
plt.tight_layout()
plt.savefig(OUT / "products_by_category.png", dpi=150)
plt.close()

ax = df["price_inr"].plot(kind="hist", bins=8, edgecolor="black")
ax.set_title("Demo Product Price Distribution")
ax.set_xlabel("Price (INR)")
ax.set_ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUT / "price_distribution.png", dpi=150)
plt.close()

print(f"\nCharts saved in: {OUT}")
print("\nReminder: this CSV is synthetic demo data, not real market/customer data.")

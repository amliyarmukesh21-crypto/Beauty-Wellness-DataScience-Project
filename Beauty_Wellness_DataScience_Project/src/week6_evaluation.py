
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# File paths
base = Path(__file__).resolve().parent.parent
output = base / "outputs"

# Load dataset
df = pd.read_csv(
    output / "week4_feature_engineered.csv"
)

# Select features
features = [
    "price_usd",
    "rating",
    "reviews",
    "limited_edition",
    "new",
    "online_only",
    "out_of_stock"
]

target = "loves_count"

df = df[features + [target]].dropna()

X = df[features]
y = df[target]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []
predictions = {}

# Train and evaluate models
for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    train_pred = model.predict(X_train)

    predictions[name] = y_pred

    results.append({
        "Model": name,
        "RMSE": np.sqrt(
            mean_squared_error(y_test, y_pred)
        ),
        "MAE": mean_absolute_error(y_test, y_pred),
        "Training_R2": r2_score(y_train, train_pred),
        "Testing_R2": r2_score(y_test, y_pred)
    })

# Performance table
results_df = pd.DataFrame(results)

print("\nWeek 6 Model Evaluation")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    output / "week6_model_evaluation.csv",
    index=False
)

print("\nModel Evaluation Completed Successfully!")

# Actual vs Predicted Graph

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    predictions["Linear Regression"],
    alpha=0.5,
    color="blue"
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Popularity")
plt.ylabel("Predicted Popularity")
plt.title("Actual vs Predicted Values")
plt.tight_layout()

plt.savefig(
    output / "week6_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# Residual Error Analysis

residuals = (
    y_test - predictions["Linear Regression"]
)

plt.figure(figsize=(8, 6))

plt.scatter(
    predictions["Linear Regression"],
    residuals,
    alpha=0.5,
    color="green"
)

plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Predicted Values")
plt.ylabel("Residual Errors")
plt.title("Residual Error Analysis")
plt.tight_layout()

plt.savefig(
    output / "week6_residual_analysis.png",
    dpi=300
)

plt.close()

print("\nBoth Evaluation Graphs Saved Successfully!")

# Training vs Testing Performance

results_df.set_index("Model")[
    ["Training_R2", "Testing_R2"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["skyblue", "orange"]
)

plt.title("Training vs Testing Performance")
plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")
plt.xticks(rotation=0)
plt.axhline(0, color="black")
plt.legend()
plt.tight_layout()

plt.savefig(
    output / "week6_train_test_comparison.png",
    dpi=300
)

plt.close()

print("\nTraining vs Testing Graph Saved Successfully!")

# Cross Validation

from sklearn.model_selection import cross_val_score

cv_results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    cv_results.append({
        "Model": name,
        "Mean_CV_R2": scores.mean(),
        "Standard_Deviation": scores.std()
    })

cv_df = pd.DataFrame(cv_results)

print("\nWeek 6 Cross Validation Results")
print(cv_df.to_string(index=False))

# Save validation results

cv_df.to_csv(
    output / "week6_cross_validation.csv",
    index=False
)

# Cross Validation Graph

plt.figure(figsize=(9, 6))

plt.bar(
    cv_df["Model"],
    cv_df["Mean_CV_R2"],
    yerr=cv_df["Standard_Deviation"],
    color=["blue", "orange", "green"],
    capsize=5
)

plt.title("Cross Validation Performance")
plt.xlabel("Machine Learning Models")
plt.ylabel("Mean R2 Score")
plt.axhline(0, color="black")
plt.tight_layout()

plt.savefig(
    output / "week6_cv_comparison.png",
    dpi=300
)

plt.close()

print("\nCross Validation Completed Successfully!")

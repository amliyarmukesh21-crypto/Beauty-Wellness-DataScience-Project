import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Week 4 dataset
df = pd.read_csv("outputs/week4_feature_engineered.csv")

print("Week 5 - Predictive Modeling")
print("Dataset Loaded Successfully!")

# Dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nAvailable Columns:")
print(df.columns.tolist())

print("\nDataset Loading Completed!")
# Step 3: Feature Selection
from sklearn.model_selection import train_test_split

features = [
    "price_usd",
    "rating",
    "reviews",
    "limited_edition",
    "new",
    "online_only",
    "out_of_stock"
]

X = df[features]
y = df["loves_count"]

print("\nSelected Features:")
print(features)

print("\nTarget Variable: loves_count")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nFeature Selection Completed!")
print("Train-Test Split Completed!")
# Step 4: Linear Regression Model

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

# Create model
lr_model = LinearRegression()

# Train model
lr_model.fit(X_train, y_train)

# Make predictions
lr_predictions = lr_model.predict(X_test)

# Evaluate model
lr_rmse = np.sqrt(
    mean_squared_error(y_test, lr_predictions)
)

lr_mae = mean_absolute_error(y_test, lr_predictions)

lr_r2 = r2_score(y_test, lr_predictions)

print("\nLinear Regression Results:")
print("RMSE:", lr_rmse)
print("MAE:", lr_mae)
print("R2 Score:", lr_r2)

print("\nLinear Regression Model Completed!")
# Step 5: Decision Tree Regression

from sklearn.tree import DecisionTreeRegressor

# Create model
dt_model = DecisionTreeRegressor(
    max_depth=10,
    random_state=42
)

# Train model
dt_model.fit(X_train, y_train)

# Make predictions
dt_predictions = dt_model.predict(X_test)

# Evaluate model
dt_rmse = np.sqrt(
    mean_squared_error(y_test, dt_predictions)
)

dt_mae = mean_absolute_error(y_test, dt_predictions)

dt_r2 = r2_score(y_test, dt_predictions)

print("\nDecision Tree Results:")
print("RMSE:", dt_rmse)
print("MAE:", dt_mae)
print("R2 Score:", dt_r2)

print("\nDecision Tree Model Completed!")
# Step 6: Random Forest Regression

from sklearn.ensemble import RandomForestRegressor

# Create model
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

# Train model
rf_model.fit(X_train, y_train)

# Make predictions
rf_predictions = rf_model.predict(X_test)

# Evaluate model
rf_rmse = np.sqrt(
    mean_squared_error(y_test, rf_predictions)
)

rf_mae = mean_absolute_error(y_test, rf_predictions)

rf_r2 = r2_score(y_test, rf_predictions)

print("\nRandom Forest Results:")
print("RMSE:", rf_rmse)
print("MAE:", rf_mae)
print("R2 Score:", rf_r2)

print("\nRandom Forest Model Completed!")
# Step 7: Model Comparison

import os
import pandas as pd

comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "RMSE": [lr_rmse, dt_rmse, rf_rmse],
    "MAE": [lr_mae, dt_mae, rf_mae],
    "R2 Score": [lr_r2, dt_r2, rf_r2]
})

print("\nModel Comparison:")
print(comparison)

best_model = comparison.loc[
    comparison["R2 Score"].idxmax()
]

print("\nBest Model:")
print(best_model)

os.makedirs("outputs", exist_ok=True)

comparison.to_csv(
    "outputs/week5_model_comparison.csv",
    index=False
)

print("\nModel Comparison Saved Successfully!")
# Step 8: Cross Validation

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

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

cv_results = []

print("\nCross Validation Results:")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    print("\nModel:", name)
    print("CV Scores:", scores)
    print("Mean R2:", scores.mean())
    print("Standard Deviation:", scores.std())

    cv_results.append({
        "Model": name,
        "Mean R2": scores.mean(),
        "Standard Deviation": scores.std()
    })

cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    "outputs/week5_cross_validation.csv",
    index=False
)

print("\nCross Validation Completed!")
print("Results Saved Successfully!")
# Step 9: Performance Visualization

import matplotlib.pyplot as plt

# RMSE Comparison
plt.figure(figsize=(9, 5))
plt.bar(comparison["Model"], comparison["RMSE"],
        color=["blue", "orange", "green"])
plt.title("Model RMSE Comparison")
plt.ylabel("RMSE")
plt.tight_layout()
plt.savefig("outputs/week5_rmse_comparison.png")
plt.close()

# R2 Score Comparison
plt.figure(figsize=(9, 5))
plt.bar(comparison["Model"], comparison["R2 Score"],
        color=["blue", "orange", "green"])
plt.title("Model R2 Score Comparison")
plt.ylabel("R2 Score")
plt.tight_layout()
plt.savefig("outputs/week5_r2_comparison.png")
plt.close()

# Cross Validation Comparison
plt.figure(figsize=(9, 5))
plt.bar(cv_df["Model"], cv_df["Mean R2"],
        color=["blue", "orange", "green"])
plt.axhline(0, color="black")
plt.title("Cross Validation Comparison")
plt.ylabel("Mean R2 Score")
plt.tight_layout()
plt.savefig("outputs/week5_cv_comparison.png")
plt.close()

print("\nPerformance Visualization Completed!")
print("All 3 Graphs Saved Successfully!")
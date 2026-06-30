"""
Task 3: Linear Regression — USA Housing Dataset
Author: Manasa Gowri Ramayanapu
Internship: ElevateLabs AI/ML Internship

This script performs:
1. Data import and preprocessing
2. Train-test split
3. Simple Linear Regression (single feature -> Price)
4. Multiple Linear Regression (all features -> Price)
5. Evaluation using MAE, MSE, RMSE, R²
6. Regression line plot + coefficient interpretation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Import and preprocess the dataset
# ---------------------------------------------------------
df = pd.read_csv("USA_Housing.csv")
print("Dataset shape:", df.shape)
print(df.head(), "\n")

# Drop non-numeric / identifier column
df = df.drop(columns=["Address"])

print("Missing values:\n", df.isnull().sum(), "\n")
print(df.describe(), "\n")

features = [
    "Avg. Area Income",
    "Avg. Area House Age",
    "Avg. Area Number of Rooms",
    "Avg. Area Number of Bedrooms",
    "Area Population",
]
target = "Price"

X = df[features]
y = df[target]

# ---------------------------------------------------------
# 2. Train-test split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}\n")

# ===========================================================
# PART A: SIMPLE LINEAR REGRESSION (Avg. Area Income -> Price)
# ===========================================================
X_train_simple = X_train[["Avg. Area Income"]]
X_test_simple = X_test[["Avg. Area Income"]]

simple_model = LinearRegression()
simple_model.fit(X_train_simple, y_train)
y_pred_simple = simple_model.predict(X_test_simple)

print("=" * 60)
print("SIMPLE LINEAR REGRESSION (Avg. Area Income -> Price)")
print("=" * 60)
print(f"Intercept: {simple_model.intercept_:.2f}")
print(f"Coefficient (Avg. Area Income): {simple_model.coef_[0]:.4f}")
print(f"MAE : {mean_absolute_error(y_test, y_pred_simple):,.2f}")
print(f"MSE : {mean_squared_error(y_test, y_pred_simple):,.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_simple)):,.2f}")
print(f"R²  : {r2_score(y_test, y_pred_simple):.4f}\n")

# Plot regression line (simple model)
plt.figure(figsize=(8, 6))
plt.scatter(X_test_simple, y_test, alpha=0.4, color="steelblue", label="Actual")
order = np.argsort(X_test_simple.values.flatten())
plt.plot(
    X_test_simple.values.flatten()[order],
    y_pred_simple[order],
    color="red",
    linewidth=2,
    label="Regression Line",
)
plt.xlabel("Avg. Area Income")
plt.ylabel("Price")
plt.title("Simple Linear Regression: Avg. Area Income vs Price")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/simple_regression_line.png")
plt.close()

# ===========================================================
# PART B: MULTIPLE LINEAR REGRESSION (all features -> Price)
# ===========================================================
multi_model = LinearRegression()
multi_model.fit(X_train, y_train)
y_pred_multi = multi_model.predict(X_test)

print("=" * 60)
print("MULTIPLE LINEAR REGRESSION (all features -> Price)")
print("=" * 60)
print(f"Intercept: {multi_model.intercept_:.2f}")
coef_df = pd.DataFrame({"Feature": features, "Coefficient": multi_model.coef_})
print(coef_df.to_string(index=False))
print(f"\nMAE : {mean_absolute_error(y_test, y_pred_multi):,.2f}")
print(f"MSE : {mean_squared_error(y_test, y_pred_multi):,.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_multi)):,.2f}")
print(f"R²  : {r2_score(y_test, y_pred_multi):.4f}\n")

coef_df.to_csv("multiple_regression_coefficients.csv", index=False)

# Actual vs Predicted plot (multiple regression)
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred_multi, alpha=0.4, color="seagreen")
lims = [min(y_test.min(), y_pred_multi.min()), max(y_test.max(), y_pred_multi.max())]
plt.plot(lims, lims, color="red", linewidth=2, label="Perfect Prediction")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Multiple Linear Regression: Actual vs Predicted Price")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/actual_vs_predicted.png")
plt.close()

# Residual plot
residuals = y_test - y_pred_multi
plt.figure(figsize=(8, 5))
sns.histplot(residuals, kde=True, color="purple")
plt.title("Residuals Distribution (Multiple Linear Regression)")
plt.xlabel("Residual (Actual - Predicted)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/residuals_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))
plt.scatter(y_pred_multi, residuals, alpha=0.4, color="darkorange")
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Price")
plt.ylabel("Residual")
plt.title("Residuals vs Predicted Values")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/residuals_vs_predicted.png")
plt.close()

# Correlation heatmap (to check multicollinearity)
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix (Multicollinearity Check)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------
# 3. Coefficient interpretation (printed summary)
# ---------------------------------------------------------
print("=" * 60)
print("COEFFICIENT INTERPRETATION")
print("=" * 60)
for f, c in zip(features, multi_model.coef_):
    print(f"-> Holding all other features constant, a 1-unit increase in "
          f"'{f}' changes Price by approximately {c:,.2f} (USD).")

print("\nAll plots saved in 'plots/' folder.")
print("Coefficients saved to 'multiple_regression_coefficients.csv'.")

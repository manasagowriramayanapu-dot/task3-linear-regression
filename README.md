# Task 3: Linear Regression — USA Housing Price Prediction

**Internship:** ElevateLabs AI/ML Internship
**Name:** Manasa Gowri Ramayanapu
**Roll No:** 24261A05R5

## 📌 Objective
Implement and understand simple and multiple linear regression to predict house prices.

## 🛠 Tools Used
- Python 3
- Pandas, NumPy
- Scikit-learn (`LinearRegression`, `train_test_split`, metrics)
- Matplotlib & Seaborn

## 📂 Dataset
USA Housing dataset (5000 rows). Features: `Avg. Area Income`, `Avg. Area House Age`, `Avg. Area Number of Rooms`, `Avg. Area Number of Bedrooms`, `Area Population`. Target: `Price`. The `Address` column was dropped as it's a non-numeric identifier with no predictive value.

## 📁 Files in this Repository
| File | Description |
|---|---|
| `linear_regression.py` | Main script — preprocessing, train/test split, simple + multiple regression, evaluation, plots |
| `USA_Housing.csv` | Dataset used |
| `multiple_regression_coefficients.csv` | Coefficients from the multiple regression model |
| `plots/simple_regression_line.png` | Simple regression: Avg. Area Income vs Price with fitted line |
| `plots/actual_vs_predicted.png` | Multiple regression: actual vs predicted prices |
| `plots/residuals_distribution.png` | Histogram of residuals (checking normality) |
| `plots/residuals_vs_predicted.png` | Residuals vs predicted (checking homoscedasticity) |
| `plots/correlation_heatmap.png` | Correlation matrix to check multicollinearity |

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python linear_regression.py
```

## 📊 What I Did
1. **Preprocessing** — Loaded the dataset, checked for missing values (none found), dropped the non-numeric `Address` column.
2. **Train-test split** — 80/20 split using `train_test_split` (`random_state=42` for reproducibility).
3. **Simple Linear Regression** — Fitted `Price ~ Avg. Area Income` using `sklearn.linear_model.LinearRegression`.
4. **Multiple Linear Regression** — Fitted `Price ~ all 5 features`.
5. **Evaluation** — Computed MAE, MSE, RMSE, and R² for both models on the test set.
6. **Visualization** — Plotted the regression line (simple model), actual-vs-predicted scatter (multiple model), and residual plots to check assumptions.

## 📈 Results

### Simple Linear Regression (Avg. Area Income → Price)
| Metric | Value |
|---|---|
| Intercept | -225,053.70 |
| Coefficient | 21.21 |
| MAE | 216,826 |
| MSE | 74,194,887,059 |
| RMSE | 272,387 |
| R² | 0.397 |

### Multiple Linear Regression (all 5 features → Price)
| Metric | Value |
|---|---|
| Intercept | -2,635,072.90 |
| MAE | 80,879 |
| MSE | 10,089,009,301 |
| RMSE | 100,444 |
| R² | 0.918 |

**Coefficients (Multiple Regression):**
| Feature | Coefficient |
|---|---|
| Avg. Area Income | 21.65 |
| Avg. Area House Age | 164,666.48 |
| Avg. Area Number of Rooms | 119,624.01 |
| Avg. Area Number of Bedrooms | 2,440.38 |
| Area Population | 15.27 |

## 🔍 Key Findings / Inferences
- **Multiple regression vastly outperforms simple regression** (R² jumps from 0.40 to 0.92), confirming that house price depends on multiple factors together, not income alone.
- **Avg. Area House Age and Avg. Area Number of Rooms have the largest coefficients**, meaning they drive the biggest swings in predicted price per unit change. (Note: Income and Population have small coefficients only because their scale is much larger — coefficient magnitude alone isn't a fair "importance" ranking unless features are standardized.)
- **Avg. Area Number of Bedrooms has a relatively small effect** once the other features are accounted for, likely because it's correlated with Number of Rooms.
- **Residuals look roughly normally distributed and centered around 0** with no strong funnel shape in the residuals-vs-predicted plot, suggesting the linear regression assumptions are reasonably well satisfied for this dataset.
- **No major multicollinearity** was found between the input features in the correlation heatmap (all pairwise correlations among predictors stayed low), so the multiple regression coefficients can be interpreted fairly directly.

## ❓ Interview Questions & Answers

**1. What assumptions does linear regression make?**
Linear regression assumes: (1) a linear relationship between predictors and the target, (2) independence of errors/observations, (3) homoscedasticity — constant variance of residuals across all predicted values, (4) normally distributed residuals, and (5) little to no multicollinearity among predictors.

**2. How do you interpret the coefficients?**
Each coefficient represents the expected change in the target variable for a one-unit increase in that feature, holding all other features constant. The sign indicates direction (positive = increases target, negative = decreases it), and the magnitude indicates the strength of effect — though magnitude comparisons across features are only fair if features are on the same scale.

**3. What is R² score and its significance?**
R² (coefficient of determination) measures the proportion of variance in the target variable that is explained by the model, ranging from 0 to 1 (can be negative for very poor models). An R² of 0.92, for example, means the model explains 92% of the variability in price. It's a quick way to judge overall model fit, though it doesn't by itself indicate whether the model is biased or whether assumptions are satisfied.

**4. When would you prefer MSE over MAE?**
MSE squares the errors, so it penalizes larger errors much more heavily than MAE, which treats all errors proportionally. MSE is preferred when large errors are especially undesirable and should be penalized more (e.g., safety-critical predictions), while MAE is more robust to outliers and gives a more interpretable "average error in original units."

**5. How do you detect multicollinearity?**
Multicollinearity can be detected using a correlation matrix/heatmap between predictor variables (high pairwise correlation, e.g. >0.8, is a red flag), or more rigorously using the Variance Inflation Factor (VIF) — a VIF above 5–10 for a feature typically indicates problematic multicollinearity.

**6. What is the difference between simple and multiple regression?**
Simple linear regression models the relationship between a target variable and a single predictor (a straight line, y = mx + c). Multiple linear regression extends this to two or more predictors, modeling the target as a weighted combination of multiple features (y = b0 + b1x1 + b2x2 + ... + bnxn).

**7. Can linear regression be used for classification?**
Not directly and not well — linear regression predicts continuous values and can produce outputs outside the [0,1] range needed for class probabilities, and it doesn't model the non-linear decision boundary well. For classification, logistic regression (which applies a sigmoid function to a linear combination of features) is the appropriate adaptation.

**8. What happens if you violate regression assumptions?**
Violating assumptions can lead to unreliable or misleading results: non-linearity causes systematic prediction errors, heteroscedasticity makes confidence intervals/standard errors invalid, multicollinearity makes coefficients unstable and hard to interpret, and non-normal residuals can affect the validity of hypothesis tests on the coefficients. The model may still produce predictions, but their statistical reliability and interpretability suffer.

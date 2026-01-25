# A Guide to Feature Engineering and Selection

## Outline
1. [What is Feature Engineering?](#what-is-feature-engineering)
2. [Creating New Features](#creating-new-features)
   - [Interaction Terms](#interaction-terms)
   - [Polynomial Features](#polynomial-features)
   - [Domain-Specific Features](#domain-specific-features)
3. [Feature Selection](#feature-selection)
   - [Why Select Features?](#why-select-features)
   - [Filter Methods](#filter-methods)
   - [Wrapper Methods](#wrapper-methods)
   - [Embedded Methods](#embedded-methods)
4. [Conclusion](#conclusion)

Feature engineering is often considered the "art" of data science. It involves creating new input features from your existing data to improve the performance of machine learning models. While better algorithms can help, better features almost always yield the biggest improvements.

## What is Feature Engineering?

Feature engineering is the process of using domain knowledge to extract features (characteristics, properties, attributes) from raw data. These features are then used to train machine learning models.

**Goal:** To highlight the relationships between the features and the target variable, making it easier for the model to learn.

## Creating New Features

Sometimes the raw data isn't enough. You need to combine or transform variables to expose patterns.

### Interaction Terms

An interaction occurs when the effect of one variable on the target depends on the value of another variable. You can capture this by multiplying two features together.

**Example:** In real estate, the value of a "large" house might depend on whether it's in a "good" neighborhood. A simple linear model might add the effects of size and location separately, but an interaction term `Size * Location_Score` captures the synergy between them.

```python
import pandas as pd
import numpy as np

# Sample Data
df = pd.DataFrame({
    'house_size': [1500, 2500, 1800, 3000, 1200],
    'neighborhood_score': [3, 5, 2, 4, 3], # Scale 1-5
    'price': [300000, 750000, 250000, 700000, 200000]
})

# Create an interaction term
df['size_x_score'] = df['house_size'] * df['neighborhood_score']

print(df[['house_size', 'neighborhood_score', 'size_x_score']])
```

### Polynomial Features

Linear models assume a straight-line relationship. If the relationship is curved (e.g., quadratic or cubic), you can create polynomial features (square or cube of a feature) to help the linear model fit the data better.

```python
from sklearn.preprocessing import PolynomialFeatures

X = df[['house_size']]

# Create polynomial features (degree 2 creates: 1, x, x^2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

X_poly_df = pd.DataFrame(X_poly, columns=['house_size', 'house_size_squared'])
print("\nPolynomial Features:")
print(X_poly_df)
```

### Domain-Specific Features

This relies on your understanding of the data.
*   **Date/Time:** Extract `day_of_week`, `is_weekend`, `hour_of_day`, `month` from a timestamp.
*   **Text:** Length of text, word count, presence of specific keywords.
*   **Business Logic:** `debt_to_income_ratio` (debt / income), `price_per_sqft` (price / size).

## Feature Selection

Adding too many features can lead to **overfitting** (the model learns noise) and the **curse of dimensionality** (data becomes sparse). Feature selection identifies the most relevant features.

### Filter Methods

These methods evaluate the relevance of features by their correlation with the target variable, independent of any machine learning model. They are fast and good for initial screening.

*   **Variance Threshold:** Remove features with zero or near-zero variance (they carry little information).
*   **Correlation Matrix:** Remove features that are highly correlated with *each other* (multicollinearity) or weakly correlated with the *target*.

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Calculate correlation matrix
corr_matrix = df.corr()

# Visualize
plt.figure(figsize=(6, 4))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# Select features highly correlated with target (e.g., > 0.5)
target_corr = abs(corr_matrix["price"])
relevant_features = target_corr[target_corr > 0.5]
print("\nRelevant Features (Correlation > 0.5):")
print(relevant_features.index.tolist())
```

### Wrapper Methods

These methods evaluate specific subsets of features by actually training a model. They are computationally expensive but often find the best subset.

*   **Recursive Feature Elimination (RFE):** Starts with all features, trains the model, finds the least important feature, removes it, and repeats until the desired number of features is reached.

```python
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

X = df[['house_size', 'neighborhood_score', 'size_x_score']]
y = df['price']

model = LinearRegression()

# Select top 1 feature
rfe = RFE(estimator=model, n_features_to_select=1)
rfe.fit(X, y)

print("\nRFE Selected Features:")
for i, col in enumerate(X.columns):
    print(f"{col}: {rfe.support_[i]} (Rank: {rfe.ranking_[i]})")
```

### Embedded Methods

These methods perform feature selection *during* the model training process. The algorithm itself decides which features are important.

*   **Lasso Regression (L1 Regularization):** Penalizes the absolute size of coefficients. It tends to shrink the coefficients of less important features to exactly zero, effectively removing them.
*   **Tree-Based Feature Importance:** Decision Trees and Random Forests calculate importance based on how much each feature decreases impurity (Gini impurity or Entropy) when splitting.

```python
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(random_state=42)
rf.fit(X, y)

print("\nRandom Forest Feature Importance:")
importances = pd.Series(rf.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False))
```

## Conclusion
Feature engineering transforms your data to better represent the underlying problem to the predictive models, resulting in improved model accuracy on unseen data. Feature selection removes irrelevant data, increasing model interpretability and reducing training time. Both are critical steps in the data science pipeline.

```
# Basic Data Mining Process Using Python

## This document outlines a step-by-step instruction for performing a basic data mining process using Python.

## Table of Contents

1. [Step 1: Define the Problem and Objectives](#step-1-define-the-problem-and-objectives)
2. [Step 2: Data Collection](#step-2-data-collection)
3. [Step 3: Data Understanding and Exploration (EDA)](#step-3-data-understanding-and-exploration-eda)
4. [Step 4: Data Preprocessing](#step-4-data-preprocessing)
5. [Step 5: Data Splitting](#step-5-data-splitting)
6. [Step 6: Model Training](#step-6-model-training)
7. [Step 7: Evaluation and Interpretation](#step-7-evaluation-and-interpretation)
8. [Step 8: Deployment (Optional)](#step-8-deployment-optional)

## Step 1: Define the Problem and Objectives

Before diving into the data, clearly define what you want to achieve.

- What question are you trying to answer?
- What insights are you hoping to gain?
- What is the business context?

**Example Questions:**

- **Classification**: Can we predict whether a customer will churn based on their usage patterns?
- **Regression**: What will be the sales revenue for the next quarter based on historical data?
- **Clustering**: Can we segment customers into distinct groups based on purchasing behavior?
- **Association**: What products are frequently bought together?
- **Anomaly Detection**: Can we identify fraudulent transactions in credit card data?
- **Time Series**: How will stock prices trend over the next month?

## Step 2: Data Collection

Gather the necessary data from various sources. This could involve databases, APIs, web scraping, or local files.

**Python Libraries:** `pandas`, `requests`, `BeautifulSoup`

**Example (from CSV):**

```python
import pandas as pd

# Load data from a CSV file
try:
    df = pd.read_csv('your_data.csv')
    print("Data loaded successfully!")
except FileNotFoundError:
    print("Error: 'your_data.csv' not found. Please ensure the file is in the correct directory.")
    df = pd.DataFrame() # Create an empty DataFrame to prevent further errors
except Exception as e:
    print(f"An error occurred while loading the data: {e}")
```

## Step 3: Data Understanding and Exploration (EDA)

Explore the data to understand its structure, content, and quality. This involves statistical summaries and visualizations.

**Python Libraries:** `pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`

**Example:**

```python
# Display the first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Get basic information about the data
print("\nDataset Info:")
df.info()

# Get descriptive statistics
print("\nDescriptive Statistics:")
print(df.describe())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Visualize distributions (example for a numerical column)
import matplotlib.pyplot as plt
import seaborn as sns

if 'your_numeric_column' in df.columns:
    plt.figure(figsize=(8, 6))
    sns.histplot(df['your_numeric_column'], kde=True)
    plt.title('Distribution of Your Numeric Column')
    plt.xlabel('Your Numeric Column')
    plt.ylabel('Frequency')
    plt.show()
else:
    print("\n'your_numeric_column' not found in DataFrame for visualization.")
```

For a more in-depth guide, see [Exploratory Data Analysis (EDA)](./exploration.md).


## Step 4: Data Preprocessing

For a more in-depth guide, see [Data Preprocessing](./data-processing.md).

Clean and transform the data to make it suitable for analysis. This is often the most time-consuming step. It involves:

- Handling missing values (imputation, deletion)
- Handling outliers
- Data transformation (normalization, standardization)
- Feature engineering
- Encoding categorical variables

**Python Libraries:** `pandas`, `sklearn.impute`, `sklearn.preprocessing`

**Example (Missing Values & Encoding):**

```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Separate features and target (if applicable)
# X = df.drop('target_column', axis=1)
# y = df['target_column']

# Identify numerical and categorical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = df.select_dtypes(include=['object', 'category']).columns

# Create preprocessing pipelines for numerical and categorical features
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')) # Impute missing numerical values with the mean
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')), # Impute missing categorical values with the mode
    ('onehot', OneHotEncoder(handle_unknown='ignore')) # One-hot encode categorical features
])

# Create a preprocessor object using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='passthrough' # Keep other columns not specified
)

# Apply preprocessing
# X_processed = preprocessor.fit_transform(X) # If you have X and y
df_processed = preprocessor.fit_transform(df) # If processing the entire DataFrame

print("\nShape of processed data:", df_processed.shape)
```

For a more in-depth guide, see [Data Preprocessing](./data-processing.md).


## Step 5: Data Splitting

Before building models, it's crucial to split your data into training and validation (or test) sets. This allows you to:
- Train the model on one portion of the data
- Evaluate its performance on unseen data
- Prevent overfitting and ensure model generalizability

**Python Libraries:** `sklearn.model_selection`

**Common Split Ratios:**
- 70/30 (70% training, 30% validation)
- 80/20 (80% training, 20% validation)
- 60/20/20 (60% training, 20% validation, 20% test)

**Example (Train-Test Split):**

```python
from sklearn.model_selection import train_test_split

# Assuming you have features (X) and target (y)
# X = df.drop('target_column', axis=1)
# y = df['target_column']

# Split data into training and test sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% for testing
    random_state=42,    # For reproducibility
    stratify=y          # Maintain class distribution (for classification)
)

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
```

**Example (Train-Validation-Test Split):**

```python
# First split: separate test set
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Second split: separate training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp  # 0.25 of 0.8 = 0.2 of total
)

print(f"Training set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Validation set size: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
```

## Step 6: Model Training

After splitting the data, train your model using the training set. Model training is the process where the algorithm learns patterns from the training data to make predictions or discover insights.

**Python Libraries:** `sklearn` (for various models like `LogisticRegression`, `KMeans`, `DecisionTreeClassifier`, `RandomForestClassifier`), `scipy`

**Key Concepts:**
- **Fitting**: The process of training a model on the training data
- **Parameters**: Internal model values learned from the training data
- **Hyperparameters**: Configuration settings chosen before training (e.g., number of clusters, learning rate)
- **Training on training set only**: Never use validation/test data during training to avoid data leakage

#### Training Supervised Learning Models

For supervised learning (classification, regression), train the model on features (X_train) and labels (y_train).

**Example (Classification with Decision Tree):**

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler

# Scale features (important for many algorithms)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Use same scaler, only transform

# Initialize the model with hyperparameters
model = DecisionTreeClassifier(
    max_depth=5,           # Maximum tree depth
    min_samples_split=10,  # Minimum samples to split a node
    random_state=42        # For reproducibility
)

# Train the model on training data
model.fit(X_train_scaled, y_train)
print("Model training completed!")

# Make predictions on test set
y_pred = model.predict(X_test_scaled)
```

**Example (Regression with Linear Regression):**

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Initialize and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.4f}")
print(f"R² Score: {r2:.4f}")
```

#### Training Unsupervised Learning Models

For unsupervised learning (clustering, dimensionality reduction), train on features only (no labels).

**Example (Clustering with K-Means):**

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Scale the training data before clustering
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Apply same scaling to test set

# Initialize K-Means with hyperparameters
kmeans = KMeans(
    n_clusters=3,      # Number of clusters
    random_state=42,   # For reproducibility
    n_init=10,         # Number of initializations
    max_iter=300       # Maximum iterations
)

# Train (fit) the model on training data
kmeans.fit(X_train_scaled)
print("K-Means training completed!")

# Predict cluster assignments for both training and test sets
train_clusters = kmeans.predict(X_train_scaled)
test_clusters = kmeans.predict(X_test_scaled)

print(f"\nTraining set cluster distribution: {np.bincount(train_clusters)}")
print(f"Test set cluster distribution: {np.bincount(test_clusters)}")

# Access cluster centers
print(f"\nCluster centers shape: {kmeans.cluster_centers_.shape}")
```

**Important Training Considerations:**

1. **Scaling**: Fit the scaler on training data only, then transform both training and test data
2. **Random State**: Set for reproducibility in algorithms with random initialization
3. **Hyperparameter Tuning**: Experiment with different hyperparameter values (covered in Step 6)
4. **Overfitting Prevention**: Monitor training vs validation performance
5. **Feature Preprocessing**: Apply all transformations (scaling, encoding) before training

**Example (Complete Training Pipeline):**

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Create a pipeline that combines preprocessing and model training
pipeline = Pipeline([
    ('scaler', StandardScaler()),           # Step 1: Scale features
    ('classifier', RandomForestClassifier(  # Step 2: Train classifier
        n_estimators=100,
        max_depth=10,
        random_state=42
    ))
])

# Train the entire pipeline
pipeline.fit(X_train, y_train)

# Make predictions (scaling is applied automatically)
y_pred = pipeline.predict(X_test)
train_score = pipeline.score(X_train, y_train)
test_score = pipeline.score(X_test, y_test)

print(f"Training accuracy: {train_score:.4f}")
print(f"Test accuracy: {test_score:.4f}")
```

## Step 7: Evaluation and Interpretation

Assess the performance of the models and interpret the results in the context of the initial problem.

- Use metrics (accuracy, precision, recall, F1-score for classification; R-squared, MSE for regression; silhouette score for clustering).
- Visualize results.

**Python Libraries:** `sklearn.metrics`, `matplotlib.pyplot`, `seaborn`

### Model Validation Techniques

Model validation ensures your model performs well on unseen data and helps detect overfitting or underfitting.

#### 1. Holdout Validation

The simplest approach using the train-test split described in Step 5 and model training from Step 6.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Train the model on training data
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Make predictions on test data
y_pred = model.predict(X_test)

# Evaluate performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
```

#### Confusion Matrix

A confusion matrix is a table that visualizes the performance of a classification model by showing the counts of true positives, true negatives, false positives, and false negatives.

**Structure:**
- **Rows**: Actual/true labels
- **Columns**: Predicted labels
- **Diagonal values**: Correct predictions
- **Off-diagonal values**: Misclassifications

**Key Metrics Derived from Confusion Matrix:**
- **Accuracy**: (TP + TN) / Total
- **Precision**: TP / (TP + FP) - How many selected items are relevant
- **Recall (Sensitivity)**: TP / (TP + FN) - How many relevant items are selected
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix as a heatmap
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix')
plt.show()

print("Confusion Matrix:")
print(cm)
```

**Alternative visualization with seaborn:**

```python
import seaborn as sns

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Visualize with seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=model.classes_,
            yticklabels=model.classes_)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Calculate per-class metrics
from sklearn.metrics import precision_recall_fscore_support

precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred)

print("\nPer-class metrics:")
for i, class_name in enumerate(model.classes_):
    print(f"{class_name}:")
    print(f"  Precision: {precision[i]:.3f}")
    print(f"  Recall: {recall[i]:.3f}")
    print(f"  F1-Score: {f1[i]:.3f}")
    print(f"  Support: {support[i]}")
```

**Interpreting the Confusion Matrix:**
- High values on the diagonal indicate good model performance
- Off-diagonal values reveal which classes are being confused
- Look for patterns: Are certain classes consistently misclassified as others?
- Use insights to improve feature engineering or address class imbalance

#### 2. Cross-Validation

More robust than holdout validation, as it uses multiple train-test splits to get a better estimate of model performance.

```python
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.tree import DecisionTreeClassifier

# Create a model
model = DecisionTreeClassifier(random_state=42)

# Perform 5-fold cross-validation
cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

print(f"Cross-Validation Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# For multiple metrics
scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
cv_results = cross_validate(model, X, y, cv=5, scoring=scoring)

for metric in scoring:
    scores = cv_results[f'test_{metric}']
    print(f"{metric.capitalize()}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
```

#### 3. Learning Curves

Visualize how model performance changes with training set size to diagnose bias/variance issues.

```python
from sklearn.model_selection import learning_curve
import numpy as np

# Generate learning curve data
train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, 
    cv=5, 
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='accuracy',
    random_state=42
)

# Calculate mean and standard deviation
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

# Plot learning curves
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, label='Training score', color='blue', marker='o')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color='blue')
plt.plot(train_sizes, val_mean, label='Cross-validation score', color='red', marker='s')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color='red')
plt.xlabel('Training Set Size')
plt.ylabel('Accuracy Score')
plt.title('Learning Curves')
plt.legend(loc='best')
plt.grid(True)
plt.show()
```

#### 4. Validation Curves

Analyze how model performance varies with different hyperparameter values.

```python
from sklearn.model_selection import validation_curve

# Example: vary max_depth for Decision Tree
param_range = np.arange(1, 21)
train_scores, val_scores = validation_curve(
    DecisionTreeClassifier(random_state=42), X, y,
    param_name='max_depth',
    param_range=param_range,
    cv=5,
    scoring='accuracy'
)

train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

# Plot validation curve
plt.figure(figsize=(10, 6))
plt.plot(param_range, train_mean, label='Training score', color='blue', marker='o')
plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.15, color='blue')
plt.plot(param_range, val_mean, label='Cross-validation score', color='red', marker='s')
plt.fill_between(param_range, val_mean - val_std, val_mean + val_std, alpha=0.15, color='red')
plt.xlabel('max_depth')
plt.ylabel('Accuracy Score')
plt.title('Validation Curve for Decision Tree max_depth')
plt.legend(loc='best')
plt.grid(True)
plt.show()
```

**Example (Silhouette Score for Clustering):**

```python
from sklearn.metrics import silhouette_score

# Calculate Silhouette Score (requires at least 2 clusters and 2 samples)
if len(set(clusters)) > 1 and df_scaled.shape[0] > 1:
    silhouette_avg = silhouette_score(df_scaled, clusters)
    print(f"\nSilhouette Score for K-Means Clustering: {silhouette_avg}")
else:
    print("\nCannot calculate Silhouette Score: Not enough clusters or samples.")
```

## Step 8: Deployment (Optional)

Integrate the chosen model into a production environment, if applicable, to make predictions or support decision-making.

**Python Libraries/Tools:** `pickle` (for saving models), `Flask`, `Django`, `FastAPI` (for API deployment)

**Example (Saving a Model):**

```python
import pickle

# Save the trained K-Means model
try:
    with open('kmeans_model.pkl', 'wb') as f:
        pickle.dump(kmeans, f)
    print("\nK-Means model saved as 'kmeans_model.pkl'")
except Exception as e:
    print(f"Error saving model: {e}")

# To load the model later:
# with open('kmeans_model.pkl', 'rb') as f:
#     loaded_model = pickle.load(f)
# print("Model loaded successfully!")
```

# Basic Data Mining Process Using Python

## Outline

1. [Step 1: Define the Problem and Objectives](#step-1-define-the-problem-and-objectives)
2. [Step 2: Data Collection](#step-2-data-collection)
3. [Step 3: Data Understanding and Exploration (EDA)](#step-3-data-understanding-and-exploration-eda)
4. [Step 4: Data Preprocessing](#step-4-data-preprocessing)
5. [Step 5: Model Building (Pattern Discovery)](#step-5-model-building-pattern-discovery)
6. [Step 6: Evaluation and Interpretation](#step-6-evaluation-and-interpretation)
7. [Step 7: Deployment (Optional)](#step-7-deployment-optional)

This document outlines a step-by-step instruction for performing a basic data mining process using Python.

## Step 1: Define the Problem and Objectives

Before diving into the data, clearly define what you want to achieve.

- What question are you trying to answer?
- What insights are you hoping to gain?
- What is the business context?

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

For a more in-depth guide, see [Exploratory Data Analysis (EDA)](./exploration.md).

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

## Step 4: Data Preprocessing

For a more in-depth guide, see [Data Preprocessing](./data-processing.md).

Clean and transform the data to make it suitable for analysis. This is often the most time-consuming step.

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

## Step 5: Model Building (Pattern Discovery)

Apply various data mining techniques (e.g., classification, clustering, regression) to find patterns and build models.

**Python Libraries:** `sklearn` (for various models like `LogisticRegression`, `KMeans`, `DecisionTreeClassifier`), `scipy`

**Example (Clustering with K-Means):**

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Assuming df_processed is ready and contains only numerical features after preprocessing
# Scale the data before clustering
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_processed)

# Apply K-Means clustering (e.g., with 3 clusters)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10) # Added n_init explicitly
clusters = kmeans.fit_predict(df_scaled)

# Add cluster labels back to the original (or processed) DataFrame for analysis
# For demonstration, let's assume df_processed can be converted back to a DataFrame for adding columns
# In a real scenario, you might add it to the original DataFrame before dropping the target
if isinstance(df_processed, pd.DataFrame):
    df_processed['cluster'] = clusters
    print("\nFirst 5 rows with cluster assignments:")
    print(df_processed.head())
else:
    print("\nClustering applied. Resulting clusters can be analyzed.")
```

## Step 6: Evaluation and Interpretation

Assess the performance of the models and interpret the results in the context of the initial problem.

- Use metrics (accuracy, precision, recall, F1-score for classification; R-squared, MSE for regression; silhouette score for clustering).
- Visualize results.

**Python Libraries:** `sklearn.metrics`, `matplotlib.pyplot`, `seaborn`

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

## Step 7: Deployment (Optional)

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

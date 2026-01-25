# Handling Imbalanced Data

## Outline
1. [What is Imbalanced Data?](#what-is-imbalanced-data)
2. [Why is it a Problem?](#why-is-it-a-problem)
3. [Techniques to Handle Imbalance](#techniques-to-handle-imbalance)
   - [Resampling Techniques](#resampling-techniques)
     - [Random Undersampling](#random-undersampling)
     - [Random Oversampling](#random-oversampling)
     - [SMOTE (Synthetic Minority Over-sampling Technique)](#smote-synthetic-minority-over-sampling-technique)
   - [Algorithmic Methods](#algorithmic-methods)
     - [Class Weights](#class-weights)
4. [Evaluation Metrics for Imbalanced Data](#evaluation-metrics-for-imbalanced-data)
5. [Conclusion](#conclusion)

## What is Imbalanced Data?

Imbalanced data occurs when the classes in a classification dataset are not represented equally. One class (the majority class) has significantly more examples than the other class (the minority class).

**Examples:**
*   **Fraud Detection:** 99.9% of transactions are legitimate, 0.1% are fraudulent.
*   **Medical Diagnosis:** 95% of patients are healthy, 5% have a rare disease.
*   **Spam Filtering:** 90% of emails are normal, 10% are spam.

## Why is it a Problem?

Most standard machine learning algorithms assume that the data is balanced. When trained on imbalanced data, they tend to be biased towards the majority class.

*   **Accuracy Paradox:** A model that simply predicts "No Fraud" for every transaction will be 99.9% accurate, but it is completely useless because it fails to detect the single most important thing: the fraud.
*   **Poor Generalization:** The model fails to learn the characteristics of the minority class effectively.

## Techniques to Handle Imbalance

There are two main approaches: modify the data (resampling) or modify the algorithm.

### Resampling Techniques

These involve changing the training data to balance the class distribution. **Crucial Note:** Always split your data into training and test sets *before* resampling. Only resample the *training* data. Never resample the test data, as it should represent the real-world distribution.

#### Random Undersampling

Randomly remove examples from the majority class to match the number of minority class examples.

*   **Pros:** Fast, reduces training data size.
*   **Cons:** Discards potentially useful information.

```python
from sklearn.utils import resample
import pandas as pd

# Assume X_train and y_train are already defined and split
# Combine them for resampling
train_data = pd.concat([X_train, y_train], axis=1)

# Separate majority and minority classes
majority = train_data[train_data.target == 0]
minority = train_data[train_data.target == 1]

# Downsample majority class
majority_downsampled = resample(majority, 
                                replace=False,    # sample without replacement
                                n_samples=len(minority), # match minority n
                                random_state=42) 

# Combine minority class with downsampled majority class
train_downsampled = pd.concat([majority_downsampled, minority])

print(train_downsampled.target.value_counts())
```

#### Random Oversampling

Randomly duplicate examples from the minority class to match the number of majority class examples.

*   **Pros:** No information loss.
*   **Cons:** Can lead to overfitting because the model sees the exact same examples multiple times.

```python
# Upsample minority class
minority_upsampled = resample(minority, 
                              replace=True,     # sample with replacement
                              n_samples=len(majority), # match majority n
                              random_state=42) 

# Combine majority class with upsampled minority class
train_upsampled = pd.concat([majority, minority_upsampled])

print(train_upsampled.target.value_counts())
```

#### SMOTE (Synthetic Minority Over-sampling Technique)

Instead of just duplicating existing examples, SMOTE creates *new*, synthetic examples that are plausible variations of the existing minority class examples. It works by selecting a minority example and finding its k-nearest neighbors.

*   **Pros:** Reduces overfitting compared to simple oversampling.
*   **Cons:** Can introduce noise if the classes are not well separated.

**Note:** Requires the `imbalanced-learn` library (`pip install imbalanced-learn`).

```python
from imblearn.over_sampling import SMOTE

# Initialize SMOTE
smote = SMOTE(random_state=42)

# Fit and apply the transform
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(y_train_smote.value_counts())
```

### Algorithmic Methods

#### Class Weights

Many scikit-learn algorithms (like `LogisticRegression`, `RandomForestClassifier`, `SVM`) have a `class_weight` parameter. Setting this to `'balanced'` automatically adjusts the weights inversely proportional to class frequencies. The model effectively gets "penalized" more for making mistakes on the minority class.

*   **Pros:** Simple to use, no need to change the dataset.
*   **Cons:** May not be sufficient for extremely imbalanced datasets.

```python
from sklearn.linear_model import LogisticRegression

# Initialize model with class_weight='balanced'
model = LogisticRegression(class_weight='balanced', random_state=42)

# Train on the original (imbalanced) training data
model.fit(X_train, y_train)
```

## Evaluation Metrics for Imbalanced Data

**Never use Accuracy** as the primary metric for imbalanced datasets. Instead, use:

*   **Precision:** Of all predicted positives, how many were actually positive? (Crucial when false positives are costly).
*   **Recall (Sensitivity):** Of all actual positives, how many were correctly identified? (Crucial when false negatives are costly, e.g., fraud, cancer).
*   **F1-Score:** The harmonic mean of Precision and Recall.
*   **AUC-ROC:** Area Under the Receiver Operating Characteristic Curve. Measures the ability of the classifier to distinguish between classes.
*   **Confusion Matrix:** To visualize the types of errors (False Positives vs. False Negatives).

## Conclusion

Imbalanced data is a common challenge. While there is no single best solution, a combination of resampling techniques (like SMOTE) and appropriate evaluation metrics (like Recall and F1-Score) allows you to build effective models that don't ignore the minority class.

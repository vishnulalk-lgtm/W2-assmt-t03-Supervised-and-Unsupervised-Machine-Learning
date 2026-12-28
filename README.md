
# Task 03 - Supervised and Unsupervised Machine Learning

## Introduction
This project is part of the Week 2 Machine Learning Assessment. It focuses on implementing supervised and unsupervised machine learning algorithms using Python.

## Models Implemented

### Classification
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

### Regression
- Linear Regression
- Ridge Regression
- Lasso Regression

### Clustering
- K-Means Clustering
- Elbow Method
- Silhouette Score

## Requirements

- Python 3.9+
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Joblib

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Dataset

The project uses the loan applicants dataset from Task 02.

Dataset location:

`data/loan_applicants.csv`

## How to Run

Run the following command:

```bash
python task03.py
```

## Project Structure

```text
Task03/
│
├── data/
│   └── loan_applicants.csv
│
├── reports/
│   ├── task03_model_results.csv
│   ├── task03_forest_features.csv
│   ├── task03_xgboost_features.csv
│   ├── task03_regression_coefficients.csv
│   ├── task03_customer_segments.csv
│   └── figures/
│       └── task03_clustering.png
│
├── task03.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Outputs

- Classification model results
- Random Forest OOB score
- Logistic Regression predictions and probabilities
- Top 5 feature importance
- Regression coefficient comparison
- Lasso zero coefficient count
- K-Means clustering results
- Elbow and Silhouette plots

## Conclusion

This project helped me understand supervised and unsupervised machine learning, model evaluation, feature importance, regression regularisation and customer segmentation using Python.

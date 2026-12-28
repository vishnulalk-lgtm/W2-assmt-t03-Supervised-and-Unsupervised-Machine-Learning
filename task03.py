
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, accuracy_score

from xgboost import XGBClassifier

import os
import warnings

warnings.filterwarnings("ignore")

# 1. Load dataset

df = pd.read_csv("data/loan_applicants.csv")

print("Dataset loaded successfully")
print(df.head())
print("\nDataset shape:", df.shape)

# 2. Feature engineering

df["application_date"] = pd.to_datetime(
    df["application_date"], errors="coerce"
)

df["application_year"] = df["application_date"].dt.year
df["application_month"] = df["application_date"].dt.month

df = df.drop(columns=["application_date"])

# Classification target
X = df.drop(columns=["default"])
y = df["default"].astype(int)

# 3. Split data into training and validation

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Preprocessing

numeric_columns = [
    "age",
    "annual_income",
    "loan_amount",
    "credit_score",
    "employment_length",
    "application_year",
    "application_month"
]

categorical_columns = [
    "loan_purpose",
    "employment_type"
]

ordinal_columns = ["education_level"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[["high_school", "bachelor", "master", "doctorate"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns)
])

# 5. Logistic Regression

log_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

log_model.fit(X_train, y_train)

log_predictions = log_model.predict(X_val)

print("\nLOGISTIC REGRESSION")
print("Validation Accuracy:", accuracy_score(y_val, log_predictions))

# Predict probabilities for 5 rows

probabilities = log_model.predict_proba(X_val.iloc[:5])
predictions = log_model.predict(X_val.iloc[:5])

print("\nProbabilities for 5 rows:")
print(probabilities)

print("\nPredictions for 5 rows:")
print(predictions)

print("\nActual values:")
print(y_val.iloc[:5].values)

# 6. Decision Tree

tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_val)

print("\nDECISION TREE")
print("Validation Accuracy:", accuracy_score(y_val, tree_predictions))

# 7. Random Forest with OOB score

forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42,
        bootstrap=True,
        oob_score=True,
        n_jobs=-1
    ))
])

forest_model.fit(X_train, y_train)

forest_predictions = forest_model.predict(X_val)

print("\nRANDOM FOREST")
print("Validation Accuracy:", accuracy_score(y_val, forest_predictions))
print("OOB Score:", forest_model.named_steps["model"].oob_score_)

# 8. XGBoost with early stopping

# Fit preprocessing on training data only
xgb_preprocessor = preprocessor

X_train_processed = xgb_preprocessor.fit_transform(X_train)
X_val_processed = xgb_preprocessor.transform(X_val)

xgb_classifier = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    early_stopping_rounds=20,
    random_state=42,
    n_jobs=-1
)

xgb_model = Pipeline([
    ("preprocessor", xgb_preprocessor),
    ("model", xgb_classifier)
])

xgb_model.fit(
    X_train,
    y_train,
    model__eval_set=[(X_val_processed, y_val)],
    model__verbose=False
)

xgb_predictions = xgb_model.predict(X_val)

print("\nXGBOOST")
print("Validation Accuracy:", accuracy_score(y_val, xgb_predictions))
print("Best iteration:", xgb_model.named_steps["model"].best_iteration)

# 9. Model results table

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Validation Score": [
        accuracy_score(y_val, log_predictions),
        accuracy_score(y_val, tree_predictions),
        accuracy_score(y_val, forest_predictions),
        accuracy_score(y_val, xgb_predictions)
    ]
})

print("\nMODEL RESULTS TABLE")
print(results.to_string(index=False))

# 10. Feature importance - Random Forest

feature_names = (
    forest_model.named_steps["preprocessor"].get_feature_names_out()
)

forest_importance = forest_model.named_steps["model"].feature_importances_

forest_features = pd.DataFrame({
    "Feature": feature_names,
    "Importance": forest_importance
}).sort_values(by="Importance", ascending=False)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(forest_features.head(5).to_string(index=False))

# 11. Feature importance - XGBoost

xgb_importance = xgb_model.named_steps["model"].feature_importances_

xgb_features = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgb_importance
}).sort_values(by="Importance", ascending=False)

print("\nTOP 5 XGBOOST FEATURES")
print(xgb_features.head(5).to_string(index=False))

# 12. Regression - predict loan amount

regression_df = df.dropna(subset=["loan_amount"]).copy()

regression_X = regression_df.drop(
    columns=["loan_amount", "default"]
)

regression_y = regression_df["loan_amount"]

regression_train_X, regression_val_X, regression_train_y, regression_val_y = (
    train_test_split(
        regression_X,
        regression_y,
        test_size=0.2,
        random_state=42
    )
)

reg_numeric = [
    "age",
    "annual_income",
    "credit_score",
    "employment_length",
    "application_year",
    "application_month"
]

reg_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, reg_numeric),
    ("categorical", categorical_pipeline, categorical_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns)
])

# Linear Regression

linear_model = Pipeline([
    ("preprocessor", reg_preprocessor),
    ("model", LinearRegression())
])

linear_model.fit(regression_train_X, regression_train_y)

# Ridge Regression

ridge_model = Pipeline([
    ("preprocessor", reg_preprocessor),
    ("model", Ridge(alpha=1.0))
])

ridge_model.fit(regression_train_X, regression_train_y)

# Lasso Regression

lasso_model = Pipeline([
    ("preprocessor", reg_preprocessor),
    ("model", Lasso(alpha=0.1, max_iter=10000))
])

lasso_model.fit(regression_train_X, regression_train_y)

# 13. Compare regression coefficients

reg_feature_names = (
    linear_model.named_steps["preprocessor"].get_feature_names_out()
)

coefficient_comparison = pd.DataFrame({
    "Feature": reg_feature_names,
    "Linear": linear_model.named_steps["model"].coef_,
    "Ridge": ridge_model.named_steps["model"].coef_,
    "Lasso": lasso_model.named_steps["model"].coef_
})

print("\nREGRESSION COEFFICIENT COMPARISON")
print(coefficient_comparison.to_string(index=False))

zero_coefficients = np.sum(
    np.isclose(lasso_model.named_steps["model"].coef_, 0)
)

print("\nLASSO ZERO COEFFICIENTS:", zero_coefficients)

# 14. K-Means clustering

cluster_columns = [
    "annual_income",
    "loan_amount",
    "credit_score"
]

cluster_data = df[cluster_columns].copy()

cluster_imputer = SimpleImputer(strategy="median")
cluster_scaled = StandardScaler().fit_transform(
    cluster_imputer.fit_transform(cluster_data)
)

inertia_values = []
silhouette_values = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(cluster_scaled)

    inertia_values.append(kmeans.inertia_)

    silhouette = silhouette_score(
        cluster_scaled,
        cluster_labels
    )

    silhouette_values.append(silhouette)

    print(
        f"K = {k} | Inertia = {kmeans.inertia_:.2f} "
        f"| Silhouette Score = {silhouette:.3f}"
    )

# 15. Plot elbow and silhouette curves

os.makedirs("reports/figures", exist_ok=True)

k_values = range(2, 9)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(k_values, inertia_values, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.subplot(1, 2, 2)
plt.plot(k_values, silhouette_values, marker="o")
plt.title("Silhouette Scores")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")

plt.tight_layout()

plt.savefig("reports/figures/task03_clustering.png")
plt.show()

# 16. Final clustering using best silhouette score

best_k = list(k_values)[np.argmax(silhouette_values)]

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["customer_segment"] = final_kmeans.fit_predict(cluster_scaled)

print("\nBEST NUMBER OF CLUSTERS:", best_k)

print("\nCUSTOMER SEGMENT DESCRIPTION")

print(
    df.groupby("customer_segment")[
        ["annual_income", "loan_amount", "credit_score"]
    ].mean().round(2)
)

# 17. Save results

os.makedirs("reports", exist_ok=True)

results.to_csv("reports/task03_model_results.csv", index=False)

forest_features.head(5).to_csv(
    "reports/task03_forest_features.csv", index=False
)

xgb_features.head(5).to_csv(
    "reports/task03_xgboost_features.csv", index=False
)

coefficient_comparison.to_csv(
    "reports/task03_regression_coefficients.csv", index=False
)

df.to_csv("reports/task03_customer_segments.csv", index=False)

print("\nTASK 03 COMPLETED SUCCESSFULLY!")
print("Results saved inside reports folder.")


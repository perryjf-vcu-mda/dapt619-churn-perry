"""Part 3: compare three models with 3-fold cross-validated AUC. Run from the repo root:  python src/train.py"""
import time

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier  # if tabicl won't install, see the Google Colab note in Part 3
from cleaning import clean, load_raw

SEED = 314

df = clean(load_raw())


# step 1: build the features X (a pandas DataFrame of numbers) and the target y
#         hint: drop customer_id and churn, one-hot encode the text columns with .to_dummies(),
#         then .to_pandas(); models can't use missing values, so handle any that are left

# step 1a: remove identifier, target, and target leakage columns
features = df.drop(["customer_id", "churn", "cancellation_reason"])

# step 1b: identify categorical columns
categorical_columns = [
    "gender",
    "contract_type",
    "payment_method",
    "paperless_billing",
    "internet_service",
    "phone_service",
    "online_security",
    "tech_support"
]

# step 1c: one-hot encode categorical columns and convert to pandas
X = features.to_dummies(columns=categorical_columns).to_pandas()

# step 1d: define the target variable
y = df["churn"].to_pandas()

# step 1e: verify dataset dimensions and check for missing values
print("Feature dimensions:", X.shape)
print("Target dimensions:", y.shape)
print("Missing feature values:", X.isna().sum().sum())


# step 2: set up 3-fold stratified cross-validation with shuffle=True and random_state=SEED

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)


# step 3: for each of the three models, run cross_val_score(..., scoring="roc_auc"),
#         and print the mean and standard deviation of the AUC and how long it took

# step 3a: define the three classification models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED)
    ),
    "Gradient Boosting": HistGradientBoostingClassifier(
        random_state=SEED
    ),
    "TabICL": TabICLClassifier(
        random_state=SEED
    )
}

# step 3b: evaluate each model using the same cross-validation settings
for name, model in models.items():

    print(f"\nEvaluating {name}...", flush=True)

    start_time = time.perf_counter()

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc",
        error_score="raise"
    )

    elapsed_time = time.perf_counter() - start_time

    # step 3c: display individual fold results and summary statistics
    print(f"Fold AUC scores: {scores.round(4)}")
    print(f"Mean AUC: {scores.mean():.4f}")
    print(f"AUC standard deviation: {scores.std():.4f}")
    print(f"Execution time: {elapsed_time:.2f} seconds")


# step 4: fit the model you picked on all of X and y, and save it together with its feature columns,
#         so the app can line up a new customer's columns with the ones the model was trained on:
#         joblib.dump({"model": model, "columns": list(X.columns)}, "models/churn_model.joblib")

# step 4a: select logistic regression based on cross-validation results
selected_model = models["Logistic Regression"]

# step 4b: train the selected model using the complete cleaned dataset
selected_model.fit(X, y)

# step 4c: save the trained model and feature columns
joblib.dump(
    {"model": selected_model, "columns": list(X.columns)},
    "models/churn_model.joblib"
)

# step 4d: confirm successful model export
print("\nSelected model: Logistic Regression")
print("Model saved to: models/churn_model.joblib")
print("Number of saved features:", len(X.columns))
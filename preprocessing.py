"""
utils/preprocessing.py

Shared data preparation, training, evaluation, and prediction utilities
for AutoValue AI.

This module automatically detects available columns in the uploaded
CarDekho CSV. It supports both the basic dataset and Car details v3.csv.
"""

import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


CURRENT_YEAR = 2026
TARGET_COLUMN = "selling_price"

POSSIBLE_COLUMNS = [
    "name", "year", "selling_price", "km_driven", "fuel",
    "seller_type", "transmission", "owner", "mileage", "engine",
    "max_power", "torque", "seats"
]

OPTIONAL_NUMERIC_COLUMNS = ["mileage", "engine", "max_power", "seats"]


def load_dataset(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Place your Kaggle CSV in the dataset folder."
        )

    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    required = ["name", "year", TARGET_COLUMN, "km_driven"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from dataset: {missing}")

    return df


def clean_numeric_text(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else np.nan


def clean_dataset(df):
    df = df.copy()
    available = [c for c in POSSIBLE_COLUMNS if c in df.columns]
    df = df[available]
    df = df.drop_duplicates().reset_index(drop=True)

    for column in ["year", TARGET_COLUMN, "km_driven", "mileage", "engine", "max_power", "seats"]:
        if column in df.columns:
            df[column] = df[column].apply(clean_numeric_text)

    df = df[df[TARGET_COLUMN].notna()]
    df = df[df[TARGET_COLUMN] > 0]
    df = df[df["year"].notna()]
    df = df[(df["year"] >= 1990) & (df["year"] <= CURRENT_YEAR)]
    df = df[df["km_driven"].notna()]
    df = df[df["km_driven"] >= 0]

    df["car_age"] = CURRENT_YEAR - df["year"].astype(int)

    for column in ["fuel", "seller_type", "transmission", "name", "owner"]:
        if column in df.columns:
            df[column] = df[column].astype(str).str.strip()
    if "owner" in df.columns:
        df["owner"] = df["owner"].str.title()

    df["brand"] = df["name"].str.split().str[0].str.title()

    q1 = df[TARGET_COLUMN].quantile(0.25)
    q3 = df[TARGET_COLUMN].quantile(0.75)
    iqr = q3 - q1
    lower = max(q1 - 3 * iqr, 0)
    upper = q3 + 3 * iqr
    df = df[(df[TARGET_COLUMN] >= lower) & (df[TARGET_COLUMN] <= upper)]

    return df.reset_index(drop=True)


def get_feature_columns(df):
    base = ["car_age", "km_driven", "brand", "fuel", "seller_type", "transmission", "owner"]
    features = [c for c in base if c in df.columns]
    for c in OPTIONAL_NUMERIC_COLUMNS:
        if c in df.columns:
            features.append(c)
    return [c for c in features if c != TARGET_COLUMN]


def build_preprocessor(feature_columns, categorical_columns, numeric_columns):
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer([
        ("num", numeric_transformer, numeric_columns),
        ("cat", categorical_transformer, categorical_columns)
    ], remainder="drop")


def train_models(df):
    feature_columns = get_feature_columns(df)
    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    categorical_columns = [c for c in feature_columns if X[c].dtype == "object"]
    numeric_columns = [c for c in feature_columns if c not in categorical_columns]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    preprocessor = build_preprocessor(feature_columns, categorical_columns, numeric_columns)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    }

    results = []
    fitted_models = {}

    for name, regressor in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": name,
            "MAE (₹)": round(mae, 2),
            "RMSE (₹)": round(rmse, 2),
            "R² Score": round(r2, 4)
        })

        fitted_models[name] = pipeline

    results_df = pd.DataFrame(results).sort_values(by="R² Score", ascending=False)
    best_model_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]

    metadata = {
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "best_model_name": best_model_name,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "dataset_rows_after_cleaning": len(df)
    }

    return results_df, best_model, best_model_name, metadata, X_train, X_test, y_train, y_test


def save_model(model, model_path):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)


def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found. Run 'python train_model.py' first.")
    return joblib.load(model_path)


def prepare_prediction_input(user_input, feature_columns):
    row = {c: user_input.get(c, np.nan) for c in feature_columns}
    input_df = pd.DataFrame([row])

    if "car_age" in feature_columns and "year" in user_input:
        input_df["car_age"] = CURRENT_YEAR - int(user_input["year"])

    return input_df[feature_columns]


def predict_price(model, user_input, feature_columns):
    input_df = prepare_prediction_input(user_input, feature_columns)
    prediction = model.predict(input_df)[0]
    return max(float(prediction), 0.0)


def get_feature_importance(model, feature_columns):
    try:
        regressor = model.named_steps["regressor"]
        preprocessor = model.named_steps["preprocessor"]

        if not hasattr(regressor, "feature_importances_"):
            return pd.DataFrame(columns=["Feature", "Importance"])

        importance_df = pd.DataFrame({
            "Feature": preprocessor.get_feature_names_out(),
            "Importance": regressor.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        return importance_df
    except Exception:
        return pd.DataFrame(columns=["Feature", "Importance"])

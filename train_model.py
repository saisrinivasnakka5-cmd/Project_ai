"""Train and compare 3 regression models on Car details v3.csv and export the best pipeline."""

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Car details v3.csv"
MODEL_DIR = BASE_DIR / "models"
BUNDLE_PATH = MODEL_DIR / "car_valuation_bundle.joblib"

RAW_FEATURE_COLS = [
    "brand",
    "brand_model",
    "year",
    "km_driven",
    "fuel",
    "transmission",
    "mileage_kmpl",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "seats",
]

FEATURE_COLS = RAW_FEATURE_COLS + ["km_per_year", "power_to_cc"]

MULTI_WORD_BRANDS = {"land": "Land Rover", "ashok": "Ashok Leyland"}


def extract_number(value):
    """Extract first positive float from strings like '23.4 kmpl' or '1248 CC'."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"[\d.]+", str(value))
    if not match:
        return np.nan
    num = float(match.group())
    return np.nan if num <= 0 else num


def torque_to_nm(value):
    """Convert mixed torque strings ('Nm' or 'kgm') into Newton-meters (Nm)."""
    if pd.isna(value):
        return np.nan
    text = str(value).replace(",", "").strip()
    match = re.match(r"([\d.]+)", text)
    if not match:
        return np.nan
    num = float(match.group(1))
    if "kgm" in text.lower() and "nm" not in text.lower() and num <= 60:
        num *= 9.81
    return np.nan if num <= 0 else num


def parse_brand_and_model(car_name: str, known_brands: set[str] | None = None) -> tuple[str, str]:
    """Split a vehicle name string into (brand, model) cleanly."""
    words = str(car_name).strip().split()
    if not words:
        return "Maruti", "Swift"

    first_low = words[0].lower()
    if first_low in MULTI_WORD_BRANDS and len(words) >= 2:
        brand = MULTI_WORD_BRANDS[first_low]
        model = words[2] if len(words) > 2 else words[1]
        return brand, model

    if known_brands:
        brand_lookup = {b.lower(): b for b in known_brands}
        if len(words) >= 2 and f"{words[0]} {words[1]}".lower() in brand_lookup:
            return brand_lookup[f"{words[0]} {words[1]}".lower()], (words[2] if len(words) > 2 else "Unknown")
        if first_low in brand_lookup:
            return brand_lookup[first_low], (words[1] if len(words) > 1 else "Unknown")
        return "Unknown", words[0]

    brand = words[0]
    model = words[1] if len(words) > 1 else "Unknown"
    return brand, model


def add_derived_features(X_in: pd.DataFrame) -> pd.DataFrame:
    """Compute usage intensity and power-to-displacement ratio features."""
    X_out = X_in.copy()
    age = np.maximum(2020.0 - X_out["year"].astype(float), 0.5)
    X_out["km_per_year"] = X_out["km_driven"].astype(float) / age
    X_out["power_to_cc"] = X_out["max_power_bhp"].astype(float) / np.maximum(
        X_out["engine_cc"].astype(float), 1.0
    )
    return X_out


def load_and_preprocess(csv_path: Path) -> pd.DataFrame:
    """Clean duplicates, missing values, units, and extract brand/model from dataset."""
    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)

    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].str.strip().replace(["", "na", "NA", "nan", "null", "None"], np.nan)

    df["max_power"] = df["max_power"].replace(["bhp", "0", "0 bhp", "0.0 bhp"], np.nan)
    df["mileage"] = df["mileage"].replace(["0", "0.0", "0 kmpl", "0.0 kmpl"], np.nan)

    df["seats"] = df["seats"].fillna(df["seats"].mode()[0]).astype(float)

    def _mileage_to_kmpl(row):
        num = extract_number(row["mileage"])
        if pd.isna(num):
            return np.nan
        if "km/kg" in str(row["mileage"]).lower():
            divisor = 1.35 if str(row["fuel"]).upper() == "LPG" else 1.40
            return num / divisor
        return num

    df["mileage_kmpl"] = df.apply(_mileage_to_kmpl, axis=1)
    df["mileage_kmpl"] = df["mileage_kmpl"].fillna(df["mileage_kmpl"].mean())

    df["engine_cc"] = df["engine"].apply(extract_number)
    df["engine_cc"] = df["engine_cc"].fillna(df["engine_cc"].median())

    df["max_power_bhp"] = df["max_power"].apply(extract_number)
    df["max_power_bhp"] = df["max_power_bhp"].fillna(df["max_power_bhp"].median())

    df["torque_nm"] = df["torque"].apply(torque_to_nm)
    df["torque_nm"] = df["torque_nm"].fillna(df["torque_nm"].median())

    parsed_bm = df["name"].apply(parse_brand_and_model)
    df["brand"] = parsed_bm.apply(lambda x: x[0])
    df["model"] = parsed_bm.apply(lambda x: x[1])
    df["brand_model"] = df["brand"] + " " + df["model"]
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn preprocessing pipeline with strong brand/model price encoding."""
    numeric_features = [
        "year",
        "km_driven",
        "mileage_kmpl",
        "engine_cc",
        "max_power_bhp",
        "torque_nm",
        "seats",
        "km_per_year",
        "power_to_cc",
    ]
    ohe_features = ["brand", "fuel", "transmission"]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ohe_features),
            ("te_brand", TargetEncoder(target_type="continuous", smooth=2.0, cv=5), ["brand"]),
            ("te_model", TargetEncoder(target_type="continuous", smooth=5.0, cv=5), ["brand_model"]),
        ]
    )


def build_catalog(df: pd.DataFrame) -> dict:
    """Build autocomplete catalog and model-to-brand lookup for frontend UX."""
    df_cat = df.copy()
    df_cat["car_label"] = df_cat["brand"] + " " + df_cat["model"]

    model_to_brand = (
        df_cat.groupby("model")["brand"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )

    popular_specs = {}
    for label, grp in df_cat.groupby("car_label"):
        popular_specs[label] = {
            "brand": grp["brand"].iloc[0],
            "model": grp["model"].iloc[0],
            "fuel": grp["fuel"].mode().iloc[0],
            "transmission": grp["transmission"].mode().iloc[0],
            "mileage": round(float(grp["mileage_kmpl"].median()), 1),
            "engine": round(float(grp["engine_cc"].median()), 0),
            "max_power": round(float(grp["max_power_bhp"].median()), 1),
            "torque": round(float(grp["torque_nm"].median()), 1),
            "seats": int(round(float(grp["seats"].mode().iloc[0]))),
            "count": int(len(grp)),
        }

    ordered_labels = [
        k for k, _ in sorted(popular_specs.items(), key=lambda kv: (-kv[1]["count"], kv[0]))
    ]

    return {
        "known_brands": sorted(df["brand"].unique().tolist()),
        "model_to_brand": model_to_brand,
        "car_labels": ordered_labels,
        "popular_specs": popular_specs,
        "max_train_year": int(df["year"].max()),
        "min_train_year": int(df["year"].min()),
    }


def train_and_select():
    df = add_derived_features(load_and_preprocess(DATA_PATH))
    X = df[FEATURE_COLS]
    y = df["selling_price"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = [
        ("Ridge Regression", lambda: Ridge(alpha=10.0)),
        (
            "Random Forest Regressor",
            lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        ),
        (
            "Gradient Boosting Regressor",
            lambda: GradientBoostingRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.85,
                random_state=42,
            ),
        ),
    ]

    comparison = []
    for name, estimator_fn in candidates:
        pipe = Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator_fn()),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        comparison.append(
            {
                "name": name,
                "r2": round(float(r2_score(y_test, preds)), 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 2),
                "rmse": round(float(root_mean_squared_error(y_test, preds)), 2),
                "estimator_fn": estimator_fn,
            }
        )

    comparison.sort(key=lambda item: item["r2"], reverse=True)
    winner = comparison[0]

    final_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("regressor", winner["estimator_fn"]()),
        ]
    )
    final_pipeline.fit(X, y)

    metrics_table = [
        {
            "name": row["name"],
            "r2": row["r2"],
            "accuracy_pct": round(row["r2"] * 100, 2),
            "mae": row["mae"],
            "rmse": row["rmse"],
            "selected": row["name"] == winner["name"],
        }
        for row in comparison
    ]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": final_pipeline,
        "selected_model": winner["name"],
        "selected_r2": winner["r2"],
        "selected_mae": winner["mae"],
        "selected_rmse": winner["rmse"],
        "model_comparison": metrics_table,
        "catalog": build_catalog(df),
        "feature_cols": FEATURE_COLS,
    }
    joblib.dump(bundle, BUNDLE_PATH)

    print("=== 3-Model Regression Comparison (80/20 Split) ===")
    for row in metrics_table:
        tag = " [SELECTED]" if row["selected"] else ""
        print(
            f"{row['name']:28s} | R2: {row['r2']:.4f} ({row['accuracy_pct']:.2f}%) | "
            f"MAE: INR {row['mae']:,.0f} | RMSE: INR {row['rmse']:,.0f}{tag}"
        )
    print(f"\nSaved winning model bundle to: {BUNDLE_PATH}")


if __name__ == "__main__":
    train_and_select()

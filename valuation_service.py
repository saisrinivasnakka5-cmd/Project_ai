"""Shared SQLite authentication, model loading, and car price/depreciation service."""

import datetime
import re
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from werkzeug.security import check_password_hash, generate_password_hash

from train_model import FEATURE_COLS, add_derived_features, parse_brand_and_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "users.db"
BUNDLE_PATH = BASE_DIR / "models" / "car_valuation_bundle.joblib"


def load_model_bundle(bundle_path: Path = BUNDLE_PATH) -> dict:
    return joblib.load(bundle_path)


def get_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    with get_db(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT,
                full_name TEXT DEFAULT '',
                email TEXT DEFAULT '',
                phone TEXT DEFAULT '',
                auth_provider TEXT NOT NULL DEFAULT 'local',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def get_user_by_id(user_id: int, db_path: Path = DEFAULT_DB_PATH) -> dict | None:
    with get_db(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, full_name, email, phone, auth_provider FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def signup_local_user(
    username: str,
    password: str,
    full_name: str = "",
    email: str = "",
    phone: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[dict | None, str | None, int]:
    """Create a local user account requiring only username and password."""
    init_db(db_path)
    username = str(username).strip()
    password = str(password)
    full_name = str(full_name).strip()
    email = str(email).strip()
    phone = str(phone).strip()

    if not username or not password:
        return None, "Username and Password are required.", 400
    if len(username) < 2:
        return None, "Username must be at least 2 characters.", 400
    if len(password) < 4:
        return None, "Password must be at least 4 characters.", 400

    pw_hash = generate_password_hash(password)
    try:
        with get_db(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO users (username, password_hash, full_name, email, phone, auth_provider)
                VALUES (?, ?, ?, ?, ?, 'local')
                """,
                (username, pw_hash, full_name, email, phone),
            )
            conn.commit()
            user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        return None, "Username already exists. Please choose another or login.", 409

    return get_user_by_id(user_id, db_path), None, 201


def login_local_user(
    username: str,
    password: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[dict | None, str | None, int]:
    """Authenticate a local user by username and password."""
    init_db(db_path)
    username = str(username).strip()
    password = str(password)

    if not username or not password:
        return None, "Username and Password are required.", 400

    with get_db(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    if not row or not row["password_hash"] or not check_password_hash(row["password_hash"], password):
        return None, "Invalid username or password.", 401

    return get_user_by_id(row["id"], db_path), None, 200


def auth_google_user(
    email: str,
    full_name: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[dict | None, str | None, int]:
    """Sign up or sign in a user via Google email."""
    init_db(db_path)
    email = str(email).strip().lower()
    full_name = str(full_name).strip()

    if not email or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return None, "Please enter a valid Google email address.", 400

    base_username = re.sub(r"[^a-zA-Z0-9._-]", "_", email.split("@")[0]) or "google_user"
    if not full_name:
        full_name = base_username.replace("_", " ").title()

    with get_db(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM users WHERE email = ? AND auth_provider = 'google'",
            (email,),
        ).fetchone()
        if existing:
            user_id = existing["id"]
        else:
            candidate_username = base_username
            suffix = 1
            while conn.execute("SELECT 1 FROM users WHERE username = ?", (candidate_username,)).fetchone():
                suffix += 1
                candidate_username = f"{base_username}_{suffix}"

            cur = conn.execute(
                """
                INSERT INTO users (username, password_hash, full_name, email, phone, auth_provider)
                VALUES (?, NULL, ?, ?, '', 'google')
                """,
                (candidate_username, full_name, email),
            )
            conn.commit()
            user_id = cur.lastrowid

    return get_user_by_id(user_id, db_path), None, 200


def resolve_brand_and_model(car_model_name: str, bundle: dict) -> tuple[str, str]:
    """Resolve user-entered car model text into (brand, model) using the trained catalog."""
    catalog = bundle["catalog"]
    known_brands = set(catalog["known_brands"])
    model_to_brand = {k.lower(): (k, v) for k, v in catalog["model_to_brand"].items()}

    brand, model = parse_brand_and_model(car_model_name, known_brands=known_brands)
    if brand == "Unknown":
        tokens = [t.lower() for t in car_model_name.strip().split()]
        for tok in tokens:
            if tok in model_to_brand:
                canonical_model, canonical_brand = model_to_brand[tok]
                return canonical_brand, canonical_model
        parts = car_model_name.strip().split()
        if len(parts) >= 2:
            return parts[0].title(), parts[1]
    else:
        if model.lower() in model_to_brand:
            model = model_to_brand[model.lower()][0]
    return brand, model


def predict_single_price(row_dict: dict, bundle: dict) -> float:
    """Predict resale price in INR, adjusting smoothly for upcoming years (> 2020)."""
    pipeline = bundle["pipeline"]
    max_train_year = bundle["catalog"]["max_train_year"]
    entered_year = int(row_dict["year"])

    eval_row = dict(row_dict)
    if entered_year > max_train_year:
        eval_row["year"] = max_train_year

    df_in = add_derived_features(pd.DataFrame([eval_row]))[FEATURE_COLS]
    base_price = float(pipeline.predict(df_in)[0])

    if entered_year > max_train_year:
        years_above = min(entered_year - max_train_year, 10)
        base_price *= 1.06 ** years_above

    return max(base_price, 25000.0)


def build_depreciation_curve(base_row: dict, current_price: float, bundle: dict) -> list[dict]:
    """Compute a 6-point (Today through +5 Years) depreciation schedule."""
    current_calendar_year = datetime.date.today().year
    curve = []
    prev_price = current_price

    for offset in range(6):
        km_future = float(base_row["km_driven"]) + offset * 10000.0
        if offset == 0:
            est_price = current_price
        else:
            aged_row = dict(base_row)
            aged_row["year"] = max(int(base_row["year"]) - offset, 1990)
            aged_row["km_driven"] = km_future
            raw_aged = predict_single_price(aged_row, bundle)
            est_price = float(np.clip(raw_aged, prev_price * 0.87, prev_price * 0.94))

        est_price = max(est_price, 25000.0)
        retained_pct = round((est_price / current_price) * 100, 1) if current_price > 0 else 100.0
        curve.append(
            {
                "year_offset": offset,
                "label": "Today" if offset == 0 else f"+{offset} Yr" if offset == 1 else f"+{offset} Yrs",
                "calendar_year": current_calendar_year + offset,
                "estimated_km": int(round(km_future)),
                "predicted_price": round(est_price, 0),
                "retained_pct": retained_pct,
            }
        )
        prev_price = est_price

    return curve


def format_inr_lakhs(amount: float) -> str:
    return f"₹{amount / 100000:.2f} Lakhs"


def format_inr(amount: float) -> str:
    return f"₹{amount:,.0f}"


def predict_valuation(payload: dict, bundle: dict) -> tuple[dict | None, str | None, int]:
    """Validate all 10 compulsory inputs and return valuation + 5-year depreciation curve."""
    required_fields = [
        ("car_model_name", "Car Model Name"),
        ("year", "Year of Manufacturing"),
        ("km_driven", "Kilometers Driven"),
        ("fuel", "Fuel Type"),
        ("transmission", "Transmission"),
        ("mileage", "Mileage"),
        ("engine", "Engine Capacity"),
        ("max_power", "Max Power"),
        ("torque", "Torque"),
        ("seats", "Number of Seats"),
    ]
    missing = [
        label
        for key, label in required_fields
        if payload.get(key) is None or str(payload.get(key, "")).strip() == ""
    ]
    if missing:
        return None, f"Please fill all compulsory fields: {', '.join(missing)}", 400

    try:
        car_model_name = str(payload["car_model_name"]).strip()
        year = int(float(payload["year"]))
        km_driven = float(payload["km_driven"])
        fuel = str(payload["fuel"]).strip()
        transmission = str(payload["transmission"]).strip()
        mileage_raw = float(payload["mileage"])
        mileage_unit = str(payload.get("mileage_unit", "kmpl")).strip().lower()
        engine_cc = float(payload["engine"])
        max_power_bhp = float(payload["max_power"])
        torque_raw = float(payload["torque"])
        torque_unit = str(payload.get("torque_unit", "Nm")).strip().lower()
        seats = float(payload["seats"])
    except (TypeError, ValueError):
        return None, "Please enter valid numeric values for all specification fields.", 400

    if not (1980 <= year <= 2030):
        return None, "Year of manufacturing must be between 1980 and 2030.", 400
    if km_driven < 0 or mileage_raw <= 0 or engine_cc <= 0 or max_power_bhp <= 0 or torque_raw <= 0:
        return None, "Numeric vehicle specifications must be positive.", 400
    if not (2 <= seats <= 16):
        return None, "Seats must be between 2 and 16.", 400

    if mileage_unit == "km/kg":
        divisor = 1.35 if fuel.upper() == "LPG" else 1.40
        mileage_kmpl = mileage_raw / divisor
    else:
        mileage_kmpl = mileage_raw

    torque_nm = torque_raw * 9.81 if torque_unit == "kgm" else torque_raw
    brand, model = resolve_brand_and_model(car_model_name, bundle)

    feature_row = {
        "brand": brand,
        "brand_model": f"{brand} {model}",
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "transmission": transmission,
        "mileage_kmpl": mileage_kmpl,
        "engine_cc": engine_cc,
        "max_power_bhp": max_power_bhp,
        "torque_nm": torque_nm,
        "seats": seats,
    }

    predicted_price = predict_single_price(feature_row, bundle)
    mae = float(bundle["selected_mae"])
    low_est = max(predicted_price - mae * 0.65, 25000.0)
    high_est = predicted_price + mae * 0.65

    return (
        {
            "predicted_price": round(predicted_price, 0),
            "formatted_price": format_inr(predicted_price),
            "formatted_lakhs": format_inr_lakhs(predicted_price),
            "price_range": {
                "low": round(low_est, 0),
                "high": round(high_est, 0),
                "formatted_low": format_inr_lakhs(low_est),
                "formatted_high": format_inr_lakhs(high_est),
            },
            "resolved_vehicle": {
                "input_name": car_model_name,
                "brand": brand,
                "model": model,
                "year": year,
                "km_driven": int(round(km_driven)),
                "fuel": fuel,
                "transmission": transmission,
                "mileage_kmpl": round(mileage_kmpl, 2),
                "engine_cc": round(engine_cc, 0),
                "max_power_bhp": round(max_power_bhp, 1),
                "torque_nm": round(torque_nm, 1),
                "seats": int(round(seats)),
            },
            "model_info": {
                "selected_model": bundle["selected_model"],
                "accuracy_pct": round(bundle["selected_r2"] * 100, 2),
                "r2": bundle["selected_r2"],
                "mae_formatted": format_inr(mae),
                "comparison": bundle["model_comparison"],
            },
            "depreciation_curve": build_depreciation_curve(feature_row, predicted_price, bundle),
        },
        None,
        200,
    )

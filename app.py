"""
app.py

AutoValue AI - Used Car Resale Price Calculator & Market Explorer.

Run with:
    streamlit run app.py
"""

import os
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from utils.preprocessing import (
    load_dataset,
    clean_dataset,
    load_model,
    predict_price,
    get_feature_importance,
    get_feature_columns,
    TARGET_COLUMN,
    CURRENT_YEAR
)
from utils.visualization import (
    bar_chart,
    horizontal_bar_chart,
    histogram_chart,
    scatter_chart,
    comparison_bar_chart,
    model_comparison_chart,
    feature_importance_chart
)


DATASET_PATH = os.path.join("dataset", "car_details.csv")
MODEL_PATH = os.path.join("models", "car_price_model.pkl")
RESULTS_PATH = os.path.join("models", "model_results.json")


st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(160deg, #020617 0%, #0B1220 55%, #101B33 100%);
            color: #FFFFFF;
        }
        section[data-testid="stSidebar"] {
            background: #060B18;
            border-right: 1px solid rgba(59,130,246,0.25);
        }
        h1, h2, h3, h4 {
            color: #FFFFFF;
        }
        .metric-card {
            background: rgba(15,23,42,0.85);
            border: 1px solid rgba(59,130,246,0.28);
            border-radius: 16px;
            padding: 20px;
            text-align: center;
            transition: transform .25s ease, box-shadow .25s ease;
        }
        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 30px rgba(59,130,246,0.22);
        }
        .metric-value {
            font-size: 26px;
            font-weight: 800;
            color: #60A5FA;
        }
        .metric-label {
            font-size: 13px;
            color: #CBD5E1;
            margin-top: 4px;
        }
        .hero {
            background: linear-gradient(120deg, rgba(59,130,246,0.16), rgba(2,6,23,0.4));
            border: 1px solid rgba(59,130,246,0.25);
            border-radius: 22px;
            padding: 34px;
        }
        .prediction-card {
            background: rgba(6,12,26,0.92);
            border: 1px solid rgba(96,165,250,0.45);
            border-radius: 20px;
            padding: 28px;
        }
        .stButton > button {
            background: linear-gradient(90deg, #2563EB, #3B82F6);
            color: white;
            font-weight: 700;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1.25rem;
        }
        .stButton > button:hover {
            filter: brightness(1.12);
        }
    </style>
    """,
    unsafe_allow_html=True
)


@st.cache_data(show_spinner="Loading and preparing dataset...")
def get_clean_data():
    raw_df = load_dataset(DATASET_PATH)
    return clean_dataset(raw_df)


@st.cache_resource(show_spinner="Loading trained model...")
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner="Loading model evaluation results...")
def get_results():
    if not os.path.exists(RESULTS_PATH):
        return None
    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def format_rupees(value):
    return f"₹{value:,.0f}"


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


try:
    df = get_clean_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

try:
    model = get_model()
except Exception as error:
    st.error(f"Unable to load trained model: {error}")
    st.info("Run 'python train_model.py' before starting the Streamlit application.")
    st.stop()

results = get_results()
feature_columns = get_feature_columns(df)


st.sidebar.markdown("## 🚗 AutoValue AI")
st.sidebar.caption("Used Car Resale Price Calculator & Market Explorer")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home Dashboard",
        "💰 Price Prediction",
        "📊 Market Explorer",
        "📉 Depreciation Analysis",
        "⚖️ Compare Cars",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Dataset records: **{len(df):,}**\n\n"
    f"Best model: **{results['best_model'] if results else 'Not available'}**"
)


if page == "🏠 Home Dashboard":
    st.markdown(
        """
        <div class="hero">
            <h1>🚗 AutoValue AI</h1>
            <h3 style='color:#93C5FD;'>Used Car Resale Price Calculator & Market Explorer</h3>
            <p style='color:#E2E8F0; max-width:900px;'>
                AutoValue AI estimates the resale value of a used car from its age, usage,
                fuel type, transmission, ownership history, and other available specifications.
                It also explores real market patterns from the CarDekho vehicle dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Total Records", f"{len(df):,}")
    with col2:
        metric_card("Average Price", format_rupees(df[TARGET_COLUMN].mean()))
    with col3:
        metric_card("Minimum Price", format_rupees(df[TARGET_COLUMN].min()))
    with col4:
        metric_card("Maximum Price", format_rupees(df[TARGET_COLUMN].max()))

    col5, col6 = st.columns(2)
    with col5:
        fuel_count = df["fuel"].nunique() if "fuel" in df.columns else 0
        metric_card("Fuel Categories", fuel_count)
    with col6:
        metric_card("Car Brands", df["brand"].nunique())

    st.markdown("### Project Introduction")
    st.write(
        """
        Used-car prices depend on multiple factors, including vehicle age, distance travelled,
        fuel type, transmission, ownership history, brand, and technical specifications.

        AutoValue AI uses historical vehicle records to learn relationships between these factors
        and observed resale prices. The application provides an estimated market value, interactive
        market analysis, depreciation trends, and side-by-side vehicle comparison.
        """
    )


elif page == "💰 Price Prediction":
    st.title("💰 Car Resale Price Prediction")
    st.write("Enter the vehicle details below to estimate its current resale value.")

    available_brands = sorted(df["brand"].dropna().unique().tolist())
    available_models = sorted(df["name"].dropna().unique().tolist())

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            brand = st.selectbox("Car Brand", available_brands)
            model_name = st.selectbox("Car Model", available_models)
            year = st.number_input("Manufacturing Year", min_value=1990, max_value=CURRENT_YEAR, value=2018)
            km_driven = st.number_input("Kilometres Driven", min_value=0, max_value=1000000, value=50000, step=1000)

        with col2:
            fuel = st.selectbox(
                "Fuel Type",
                sorted(df["fuel"].dropna().unique().tolist()) if "fuel" in df.columns else ["Petrol"]
            )
            seller_type = st.selectbox(
                "Seller Type",
                sorted(df["seller_type"].dropna().unique().tolist()) if "seller_type" in df.columns else ["Individual"]
            )
            transmission = st.selectbox(
                "Transmission",
                sorted(df["transmission"].dropna().unique().tolist()) if "transmission" in df.columns else ["Manual"]
            )
            owner = st.selectbox(
                "Previous Owner",
                sorted(df["owner"].dropna().unique().tolist()) if "owner" in df.columns else ["First Owner"]
            )

        st.markdown("#### Optional Specifications")
        col3, col4, col5, col6 = st.columns(4)

        with col3:
            mileage = st.number_input("Mileage (km/l)", min_value=0.0, max_value=100.0, value=18.0)
        with col4:
            engine = st.number_input("Engine Capacity (cc)", min_value=0, max_value=10000, value=1200)
        with col5:
            max_power = st.number_input("Maximum Power (bhp)", min_value=0.0, max_value=1000.0, value=80.0)
        with col6:
            seats = st.number_input("Number of Seats", min_value=2, max_value=20, value=5)

        submitted = st.form_submit_button("PREDICT RESALE PRICE")

    if submitted:
        if year > CURRENT_YEAR:
            st.error("Manufacturing year cannot be in the future.")
            st.stop()

        user_input = {
            "brand": brand,
            "name": model_name,
            "year": int(year),
            "car_age": CURRENT_YEAR - int(year),
            "km_driven": float(km_driven),
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner
        }

        if "mileage" in feature_columns:
            user_input["mileage"] = mileage
        if "engine" in feature_columns:
            user_input["engine"] = engine
        if "max_power" in feature_columns:
            user_input["max_power"] = max_power
        if "seats" in feature_columns:
            user_input["seats"] = seats

        with st.spinner("Calculating estimated resale price..."):
            try:
                predicted_price = predict_price(model, user_input, feature_columns)
            except Exception as error:
                st.error(f"Prediction failed: {error}")
                st.stop()

        st.markdown("### Estimated Resale Value")
        st.markdown(
            f"""
            <div class="prediction-card">
                <h1 style='color:#60A5FA; margin:0;'>{format_rupees(predicted_price)}</h1>
                <p style='color:#CBD5E1;'>
                    This is an estimated market value based on historical CarDekho records.
                    It is not a guaranteed selling price.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        specification_df = pd.DataFrame(
            [
                ["Car Brand", brand],
                ["Car Model", model_name],
                ["Manufacturing Year", int(year)],
                ["Car Age", f"{CURRENT_YEAR - int(year)} years"],
                ["Kilometres Driven", f"{int(km_driven):,} km"],
                ["Fuel Type", fuel],
                ["Seller Type", seller_type],
                ["Transmission", transmission],
                ["Previous Owner", owner]
            ],
            columns=["Specification", "Value"]
        )

        if "mileage" in feature_columns:
            specification_df.loc[len(specification_df)] = ["Mileage", f"{mileage} km/l"]
        if "engine" in feature_columns:
            specification_df.loc[len(specification_df)] = ["Engine Capacity", f"{int(engine)} cc"]
        if "max_power" in feature_columns:
            specification_df.loc[len(specification_df)] = ["Maximum Power", f"{max_power} bhp"]
        if "seats" in feature_columns:
            specification_df.loc[len(specification_df)] = ["Seats", int(seats)]

        st.dataframe(specification_df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Prediction Summary",
            data=specification_df.to_csv(index=False).encode("utf-8"),
            file_name="autovalue_prediction_summary.csv",
            mime="text/csv"
        )


elif page == "📊 Market Explorer":
    st.title("📊 Market Explorer")
    st.write("Explore actual selling-price patterns from the uploaded CarDekho dataset.")

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_brands = st.multiselect(
            "Brand",
            sorted(df["brand"].dropna().unique().tolist()),
            default=sorted(df["brand"].dropna().unique().tolist())[:10]
        )

    with col2:
        selected_fuel = st.multiselect(
            "Fuel Type",
            sorted(df["fuel"].dropna().unique().tolist()) if "fuel" in df.columns else [],
            default=sorted(df["fuel"].dropna().unique().tolist()) if "fuel" in df.columns else []
        )

    with col3:
        selected_transmission = st.multiselect(
            "Transmission",
            sorted(df["transmission"].dropna().unique().tolist()) if "transmission" in df.columns else [],
            default=sorted(df["transmission"].dropna().unique().tolist()) if "transmission" in df.columns else []
        )

    col4, col5 = st.columns(2)

    with col4:
        year_range = st.slider(
            "Manufacturing Year",
            int(df["year"].min()),
            int(df["year"].max()),
            (int(df["year"].min()), int(df["year"].max()))
        )

    with col5:
        price_min, price_max = st.slider(
            "Price Range (₹)",
            int(df[TARGET_COLUMN].min()),
            int(df[TARGET_COLUMN].max()),
            (int(df[TARGET_COLUMN].min()), int(df[TARGET_COLUMN].max())),
            format="₹%d"
        )

    filtered_df = df.copy()

    if selected_brands:
        filtered_df = filtered_df[filtered_df["brand"].isin(selected_brands)]
    if selected_fuel and "fuel" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["fuel"].isin(selected_fuel)]
    if selected_transmission and "transmission" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["transmission"].isin(selected_transmission)]

    filtered_df = filtered_df[
        filtered_df["year"].between(year_range[0], year_range[1]) &
        filtered_df[TARGET_COLUMN].between(price_min, price_max)
    ]

    if filtered_df.empty:
        st.warning("No vehicles match the selected filters.")
        st.stop()

    st.info(f"Showing **{len(filtered_df):,}** vehicles after filtering.")

    if "fuel" in filtered_df.columns:
        fuel_price = filtered_df.groupby("fuel")[TARGET_COLUMN].mean().reset_index()
        st.plotly_chart(bar_chart(fuel_price, "fuel", TARGET_COLUMN, "Average Selling Price by Fuel Type"), use_container_width=True)

    if "transmission" in filtered_df.columns:
        transmission_price = filtered_df.groupby("transmission")[TARGET_COLUMN].mean().reset_index()
        st.plotly_chart(bar_chart(transmission_price, "transmission", TARGET_COLUMN, "Average Selling Price by Transmission"), use_container_width=True)

    st.plotly_chart(histogram_chart(filtered_df, TARGET_COLUMN, "Selling Price Distribution"), use_container_width=True)
    st.plotly_chart(scatter_chart(filtered_df, "car_age", TARGET_COLUMN, "Car Age vs Selling Price", "fuel"), use_container_width=True)
    st.plotly_chart(scatter_chart(filtered_df, "km_driven", TARGET_COLUMN, "Kilometres Driven vs Selling Price", "transmission"), use_container_width=True)

    top_models = (
        filtered_df.groupby("name")[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    st.plotly_chart(horizontal_bar_chart(top_models, TARGET_COLUMN, "name", "Top 10 Expensive Car Models"), use_container_width=True)

    brand_price = (
        filtered_df.groupby("brand")[TARGET_COLUMN]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    st.plotly_chart(horizontal_bar_chart(brand_price, TARGET_COLUMN, "brand", "Brand-wise Average Selling Price"), use_container_width=True)


elif page == "📉 Depreciation Analysis":
    st.title("📉 Car Depreciation Analysis")
    st.write(
        "This page shows approximate price trends by vehicle age in the dataset. "
        "It is not a longitudinal valuation of one individual car."
    )

    selected_brand = st.selectbox("Select Car Brand", sorted(df["brand"].dropna().unique().tolist()))
    brand_df = df[df["brand"] == selected_brand].copy()

    age_trend = (
        brand_df.groupby("car_age")[TARGET_COLUMN]
        .mean()
        .reset_index()
        .sort_values("car_age")
    )

    st.plotly_chart(
        px.line(age_trend, x="car_age", y=TARGET_COLUMN, markers=True, color_discrete_sequence=["#60A5FA"]),
        use_container_width=True
    )

    first_age = age_trend["car_age"].min()
    base_price = age_trend.loc[age_trend["car_age"] == first_age, TARGET_COLUMN].iloc[0]
    age_trend["Price Reduction (%)"] = ((base_price - age_trend[TARGET_COLUMN]) / base_price * 100).clip(lower=0)

    st.plotly_chart(bar_chart(age_trend, "car_age", "Price Reduction (%)", "Approximate Price Reduction by Car Age"), use_container_width=True)

    if "fuel" in df.columns:
        fuel_age_trend = brand_df.groupby(["fuel", "car_age"])[TARGET_COLUMN].mean().reset_index()
        st.plotly_chart(
            px.line(fuel_age_trend, x="car_age", y=TARGET_COLUMN, color="fuel", markers=True),
            use_container_width=True
        )


elif page == "⚖️ Compare Cars":
    st.title("⚖️ Compare Cars")
    st.write("Select two or three vehicles to compare their specifications and predicted resale prices.")

    car_options = sorted(df["name"].dropna().unique().tolist())
    selected_cars = st.multiselect("Select Cars", car_options, default=car_options[:2], max_selections=3)

    if len(selected_cars) < 2:
        st.info("Select at least two cars to compare.")
        st.stop()

    comparison_rows = []

    for car_name in selected_cars:
        car_rows = df[df["name"] == car_name]
        if car_rows.empty:
            continue

        representative = car_rows.median(numeric_only=True)
        car_age = CURRENT_YEAR - representative["year"]
        brand = car_rows["brand"].iloc[0]
        fuel = car_rows["fuel"].iloc[0] if "fuel" in car_rows.columns else "Not available"
        transmission = car_rows["transmission"].iloc[0] if "transmission" in car_rows.columns else "Not available"
        owner = car_rows["owner"].iloc[0] if "owner" in car_rows.columns else "Not available"

        prediction_input = {
            "brand": brand,
            "name": car_name,
            "year": int(representative["year"]),
            "car_age": int(car_age),
            "km_driven": float(representative["km_driven"]),
            "fuel": fuel,
            "seller_type": car_rows["seller_type"].iloc[0] if "seller_type" in car_rows.columns else "Individual",
            "transmission": transmission,
            "owner": owner
        }

        if "mileage" in feature_columns and not pd.isna(representative.get("mileage", np.nan)):
            prediction_input["mileage"] = float(representative["mileage"])
        if "engine" in feature_columns and not pd.isna(representative.get("engine", np.nan)):
            prediction_input["engine"] = float(representative["engine"])
        if "max_power" in feature_columns and not pd.isna(representative.get("max_power", np.nan)):
            prediction_input["max_power"] = float(representative["max_power"])
        if "seats" in feature_columns and not pd.isna(representative.get("seats", np.nan)):
            prediction_input["seats"] = float(representative["seats"])

        predicted_price = predict_price(model, prediction_input, feature_columns)

        comparison_rows.append({
            "Car": car_name,
            "Manufacturing Year": int(representative["year"]),
            "Kilometres Driven": int(representative["km_driven"]),
            "Fuel Type": fuel,
            "Transmission": transmission,
            "Engine": int(representative["engine"]) if "engine" in representative and not pd.isna(representative["engine"]) else "Not available",
            "Mileage": round(float(representative["mileage"]), 2) if "mileage" in representative and not pd.isna(representative["mileage"]) else "Not available",
            "Predicted Resale Price": predicted_price
        })

    comparison_df = pd.DataFrame(comparison_rows)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    chart_df = comparison_df.set_index("Car")[["Predicted Resale Price"]].T.reset_index()
    chart_df = chart_df.rename(columns={"index": "Specification"})
    st.plotly_chart(comparison_bar_chart(chart_df, "Predicted Resale Price Comparison"), use_container_width=True)


elif page == "ℹ️ About Project":
    st.title("ℹ️ About Project")

    st.markdown("### Project Introduction")
    st.write(
        """
        **AutoValue AI** is a machine-learning web application that estimates the resale price
        of used cars and explores market pricing patterns. It was developed as an academic
        capstone project for the Introduction to Artificial Intelligence subject.
        """
    )

    st.markdown("### Problem Statement")
    st.write(
        """
        Buyers and sellers often find it difficult to determine a fair resale price for a used car.
        Vehicle value is affected by age, distance travelled, fuel type, transmission, ownership
        history, brand, and technical specifications. This project uses historical vehicle data to
        provide a data-driven estimated resale price.
        """
    )

    st.markdown("### Objectives")
    st.write(
        """
        - Predict used-car resale prices from vehicle characteristics.  
        - Compare Linear Regression, Decision Tree, and Random Forest models.  
        - Select the best model using test-set MAE, RMSE, and R² score.  
        - Visualise actual market trends using interactive charts.  
        - Analyse approximate depreciation by vehicle age and fuel type.  
        - Provide an easy-to-use dashboard for non-technical users.  
        """
    )

    st.markdown("### Dataset Details")
    st.write(
        """
        The application uses the Kaggle **Vehicle dataset from CarDekho**. The basic dataset contains
        car name, manufacturing year, selling price, kilometres driven, fuel type, seller type,
        transmission, and owner information. Extended versions may also include mileage, engine,
        maximum power, torque, and seats.
        """
    )

    st.markdown("### Technologies Used")
    st.write(
        """
        - Python  
        - Pandas and NumPy  
        - Scikit-learn  
        - Matplotlib and Seaborn  
        - Plotly  
        - Streamlit  
        - Joblib  
        """
    )

    st.markdown("### Machine Learning Algorithms")
    st.write(
        """
        - Linear Regression  
        - Decision Tree Regressor  
        - Random Forest Regressor  
        """
    )

    if results:
        st.markdown("### Model Comparison")
        comparison_df = pd.DataFrame(results["model_comparison"])
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        st.plotly_chart(model_comparison_chart(comparison_df), use_container_width=True)

        st.markdown("### Random Forest Feature Importance")
        importance_df = pd.DataFrame(results["feature_importance"])

        if not importance_df.empty:
            st.plotly_chart(feature_importance_chart(importance_df), use_container_width=True)

    st.markdown("### Team Details")
    st.write(
        """
        **Team Roll Numbers:** 4, 5, 6  
        **Course:** Introduction to Artificial Intelligence  
        **Project:** Used Car Resale Price Calculator  
        """
    )

"""Pure-Python Streamlit frontend for AutoOrange Car Resale Price Calculator."""

import html

import matplotlib.pyplot as plt
import streamlit as st

from valuation_service import (
    auth_google_user,
    load_model_bundle,
    login_local_user,
    predict_valuation,
    signup_local_user,
)

st.set_page_config(
    page_title="AutoOrange · Car Resale Price Calculator",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_MODEL_OPTION = "Other (Type custom model name)"
VALUATION_KEYS = [
    "val_car_select",
    "val_custom_model",
    "val_year",
    "val_km_driven",
    "val_fuel",
    "val_transmission",
    "val_mileage",
    "val_mileage_unit",
    "val_engine",
    "val_max_power",
    "val_torque",
    "val_torque_unit",
    "val_seats",
]


@st.cache_resource
def get_bundle() -> dict:
    return load_model_bundle()


def inject_white_orange_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #FFF9F5 0%, #FFFFFF 35%);
            color: #1E293B;
        }
        .stMainBlockContainer,
        .block-container {
            width: 100% !important;
            max-width: 1200px !important;
            padding-top: 3.5rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            margin: 0 auto !important;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        section.main {
            width: 100% !important;
            max-width: 100% !important;
        }
        .ao-dep-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.78rem;
            margin-top: 10px;
        }
        .ao-dep-table th,
        .ao-dep-table td {
            padding: 6px 5px;
            border-bottom: 1px solid #E2E8F0;
            text-align: left;
        }
        .ao-dep-table th {
            background: #FFF7ED;
            color: #9A3412;
            font-weight: 700;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-color: #FED7AA !important;
            border-radius: 16px;
        }
        .ao-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: #FFEDD5;
            color: #C2410C;
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            margin-bottom: 12px;
        }
        .ao-hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.15;
            color: #1E293B;
            margin: 0 0 12px 0;
        }
        .ao-hero-copy {
            color: #475569;
            font-size: 1rem;
            margin-bottom: 20px;
        }
        .ao-stat-card {
            background: #FFFFFF;
            border: 1px solid #FED7AA;
            border-radius: 12px;
            padding: 14px;
            box-shadow: 0 2px 8px rgba(249, 115, 22, 0.08);
        }
        .ao-stat-val {
            font-size: 1.25rem;
            font-weight: 800;
            color: #EA580C;
            display: block;
        }
        .ao-stat-lbl {
            font-size: 0.8rem;
            color: #64748B;
        }
        .ao-optional-banner {
            background: #FFF7ED;
            border: 1px dashed #FDBA74;
            border-radius: 10px;
            padding: 8px 12px;
            color: #C2410C;
            font-size: 0.82rem;
            font-weight: 700;
            margin: 10px 0 8px 0;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .ao-price-banner {
            background: linear-gradient(135deg, #F97316, #EA580C);
            color: #FFFFFF;
            border-radius: 14px;
            padding: 22px 18px;
            text-align: center;
            box-shadow: 0 10px 24px rgba(249, 115, 22, 0.24);
            margin-bottom: 14px;
        }
        .ao-price-kicker {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            opacity: 0.92;
        }
        .ao-price-main {
            font-size: 2.2rem;
            font-weight: 800;
            margin: 4px 0;
        }
        .ao-price-sub {
            font-size: 0.95rem;
            font-weight: 600;
        }
        .ao-price-range {
            display: inline-block;
            margin-top: 8px;
            background: rgba(255, 255, 255, 0.2);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.84rem;
        }
        .ao-vpill {
            display: inline-block;
            background: #FFF7ED;
            border: 1px solid #FED7AA;
            color: #C2410C;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin: 3px 4px 3px 0;
        }
        .ao-model-card {
            background: #FFFFFF;
            border: 1.5px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px;
        }
        .ao-model-winner {
            background: #FFF7ED;
            border: 1.5px solid #F97316;
            border-radius: 12px;
            padding: 14px;
        }
        .ao-selected-badge {
            background: #EA580C;
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 999px;
            float: right;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "user" not in st.session_state:
        st.session_state["user"] = None
    if "auth_mode" not in st.session_state:
        st.session_state["auth_mode"] = "login"
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None


def reset_valuation_state() -> None:
    st.session_state["last_result"] = None
    for key in VALUATION_KEYS:
        if key in st.session_state:
            del st.session_state[key]


def handle_logout() -> None:
    st.session_state["user"] = None
    st.session_state["auth_mode"] = "login"
    reset_valuation_state()


def apply_model_specs(car_label: str, bundle: dict) -> None:
    """Populate typical specifications when a known car model is selected."""
    specs = bundle["catalog"]["popular_specs"].get(car_label)
    if not specs:
        return
    st.session_state["val_fuel"] = specs["fuel"]
    st.session_state["val_transmission"] = specs["transmission"]
    st.session_state["val_mileage"] = float(specs["mileage"])
    st.session_state["val_mileage_unit"] = "kmpl"
    st.session_state["val_engine"] = int(specs["engine"])
    st.session_state["val_max_power"] = float(specs["max_power"])
    st.session_state["val_torque"] = float(specs["torque"])
    st.session_state["val_torque_unit"] = "Nm"
    st.session_state["val_seats"] = int(specs["seats"])


def on_car_model_change(bundle: dict) -> None:
    selected = st.session_state.get("val_car_select")
    if selected and selected != CUSTOM_MODEL_OPTION:
        apply_model_specs(selected, bundle)


def fill_sample_car(bundle: dict) -> None:
    st.session_state["val_car_select"] = "Maruti Swift"
    st.session_state["val_custom_model"] = ""
    st.session_state["val_year"] = 2019
    st.session_state["val_km_driven"] = 38000
    apply_model_specs("Maruti Swift", bundle)


@st.dialog("Sign up with Google")
def open_google_dialog() -> None:
    st.write("Select or enter your Google account to continue straight to AutoOrange.")

    if st.button("Continue as Anjali Demo (anjali.demo@gmail.com)", width="stretch", type="primary"):
        user, err, _ = auth_google_user("anjali.demo@gmail.com", "Anjali Demo")
        if err:
            st.error(err)
        else:
            st.session_state["user"] = user
            st.rerun()

    st.divider()
    with st.form("google_dialog_form"):
        g_email = st.text_input("Google Email *", placeholder="yourname@gmail.com")
        g_name = st.text_input("Display Name (Optional)", placeholder="Your Name")
        submitted = st.form_submit_button("Continue with Google", width="stretch")
        if submitted:
            user, err, _ = auth_google_user(g_email, g_name)
            if err:
                st.error(err)
            else:
                st.session_state["user"] = user
                st.rerun()


def render_auth_page(bundle: dict) -> None:
    selected_model = bundle["selected_model"]
    r2_pct = round(bundle["selected_r2"] * 100, 2)

    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        st.markdown('<div class="ao-pill">🟠 Smart Regression Valuation</div>', unsafe_allow_html=True)
        st.markdown('<h1 class="ao-hero-title">Know Your Car\'s True Resale Value</h1>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="ao-hero-copy">Powered by <strong>{html.escape(selected_model)}</strong> '
            f'({r2_pct}% R² accuracy) trained across real vehicle listings to estimate prices and 5-year depreciation curves.</p>',
            unsafe_allow_html=True,
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                f'<div class="ao-stat-card"><span class="ao-stat-val">{r2_pct}%</span>'
                '<span class="ao-stat-lbl">Model R² Accuracy</span></div>',
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                '<div class="ao-stat-card"><span class="ao-stat-val">3 Models</span>'
                '<span class="ao-stat-lbl">Benchmarked</span></div>',
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                '<div class="ao-stat-card"><span class="ao-stat-val">5-Year</span>'
                '<span class="ao-stat-lbl">Depreciation Curve</span></div>',
                unsafe_allow_html=True,
            )

    with right_col:
        with st.container(border=True):
            if st.session_state["auth_mode"] == "login":
                st.subheader("Welcome Back")
                st.caption("Sign in with your username and password to open the Car Valuation Home page.")

                with st.form("login_form"):
                    username = st.text_input("Username *", placeholder="Enter your username")
                    password = st.text_input("Password *", type="password", placeholder="Enter your password")
                    login_submit = st.form_submit_button("Login", type="primary", width="stretch")

                if login_submit:
                    user, err, _ = login_local_user(username, password)
                    if err:
                        st.error(err)
                    else:
                        st.session_state["user"] = user
                        st.rerun()

                st.markdown("<div style='text-align:center;color:#64748B;margin:6px 0;'>— or —</div>", unsafe_allow_html=True)

                if st.button("🔵 Sign up with Google", key="google_from_login", width="stretch"):
                    open_google_dialog()

                st.divider()
                c_txt, c_btn = st.columns([1.4, 1])
                with c_txt:
                    st.markdown("<p style='padding-top:6px;color:#64748B;'>Don't have an account?</p>", unsafe_allow_html=True)
                with c_btn:
                    if st.button("Sign up", key="switch_to_signup", width="stretch"):
                        st.session_state["auth_mode"] = "signup"
                        st.rerun()

            else:
                st.subheader("Create Account")
                st.caption("**Username** and **Password** must be filled; remaining details are optional.")

                with st.form("signup_form"):
                    s_user = st.text_input("Username * (Required)", placeholder="Choose a username")
                    s_pass = st.text_input("Password * (Required)", type="password", placeholder="Create a password (min 4 chars)")

                    st.markdown('<div class="ao-optional-banner">Optional Details</div>', unsafe_allow_html=True)
                    s_name = st.text_input("Full Name (Optional)", placeholder="e.g. Anjali Sharma")
                    o1, o2 = st.columns(2)
                    with o1:
                        s_email = st.text_input("Email (Optional)", placeholder="you@example.com")
                    with o2:
                        s_phone = st.text_input("Phone (Optional)", placeholder="9876543210")

                    signup_submit = st.form_submit_button("Sign Up", type="primary", width="stretch")

                if signup_submit:
                    user, err, _ = signup_local_user(s_user, s_pass, s_name, s_email, s_phone)
                    if err:
                        st.error(err)
                    else:
                        st.session_state["user"] = user
                        st.rerun()

                st.markdown("<div style='text-align:center;color:#64748B;margin:6px 0;'>— or —</div>", unsafe_allow_html=True)

                if st.button("🔵 Sign up with Google", key="google_from_signup", width="stretch"):
                    open_google_dialog()

                st.divider()
                c_txt, c_btn = st.columns([1.4, 1])
                with c_txt:
                    st.markdown("<p style='padding-top:6px;color:#64748B;'>Already have an account?</p>", unsafe_allow_html=True)
                with c_btn:
                    if st.button("Back to Login", key="switch_to_login", width="stretch"):
                        st.session_state["auth_mode"] = "login"
                        st.rerun()


def render_depreciation_figure(curve: list[dict]) -> plt.Figure:
    """Create a White & Orange Matplotlib figure for the 5-year depreciation curve."""
    labels = [pt["label"] for pt in curve]
    prices_lakhs = [pt["predicted_price"] / 100000.0 for pt in curve]

    fig, ax = plt.subplots(figsize=(6.2, 3.1), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.plot(labels, prices_lakhs, color="#EA580C", linewidth=2.8, marker="o", markersize=7, markerfacecolor="#F97316", markeredgecolor="#FFFFFF", markeredgewidth=1.8)
    ax.fill_between(labels, prices_lakhs, color="#F97316", alpha=0.16)

    for idx, (lbl, val) in enumerate(zip(labels, prices_lakhs)):
        ax.annotate(
            f"₹{val:.2f}L",
            (idx, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#9A3412",
        )

    ax.set_ylim(max(0, min(prices_lakhs) * 0.8), max(prices_lakhs) * 1.15)
    ax.set_ylabel("Value (₹ Lakhs)", fontsize=9, color="#475569", fontweight="bold")
    ax.grid(axis="y", linestyle="--", color="#FED7AA", alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9)
    fig.tight_layout()
    return fig


def render_home_page(bundle: dict) -> None:
    user = st.session_state["user"]
    display_user = f"{user['full_name']} (@{user['username']})" if user.get("full_name") else f"@{user['username']}"
    selected_model = bundle["selected_model"]
    r2_pct = round(bundle["selected_r2"] * 100, 2)

    # Top Header Bar
    h_left, h_mid, h_right = st.columns([2.2, 1.5, 1.0])
    with h_left:
        st.markdown("## 🟠 AutoOrange Valuation")
        st.caption("Python Regression Resale Price & 5-Year Depreciation Engine")
    with h_mid:
        st.markdown(
            f'<div style="padding-top:14px;"><span class="ao-pill">Active: {html.escape(selected_model)} ({r2_pct}% R²)</span></div>',
            unsafe_allow_html=True,
        )
    with h_right:
        st.markdown(f"<p style='text-align:right;margin-bottom:4px;font-weight:600;'>{html.escape(display_user)}</p>", unsafe_allow_html=True)
        st.button("Logout", on_click=handle_logout, width="stretch")

    # 3-Model Comparison Card
    with st.container(border=True):
        c_title, c_badge = st.columns([3, 1])
        with c_title:
            st.markdown("### 3-Model Regression Evaluation")
            st.caption("Benchmarked on an 80/20 split of `Car details v3.csv`; highest-accuracy model is selected automatically.")
        with c_badge:
            st.markdown(
                f'<div style="text-align:right;padding-top:8px;"><span class="ao-pill">Winner: {html.escape(selected_model)}</span></div>',
                unsafe_allow_html=True,
            )

        m_cols = st.columns(3)
        for col, m in zip(m_cols, bundle["model_comparison"]):
            card_cls = "ao-model-winner" if m["selected"] else "ao-model-card"
            badge_html = '<span class="ao-selected-badge">Selected</span>' if m["selected"] else ""
            with col:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div style="margin-bottom:8px;"><strong>{html.escape(m["name"])}</strong>{badge_html}</div>
                        <div style="font-size:0.85rem;color:#475569;">
                            R² Accuracy: <strong>{m["accuracy_pct"]}%</strong><br/>
                            MAE: <strong>₹{m["mae"]:,.0f}</strong> &nbsp;|&nbsp; RMSE: <strong>₹{m["rmse"]:,.0f}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.write("")
    form_col, result_col = st.columns([1.05, 0.95], gap="large")

    # Left Column: 10 Compulsory Input Fields
    with form_col:
        with st.container(border=True):
            fh_l, fh_r = st.columns([1.25, 1])
            with fh_l:
                st.subheader("Enter Vehicle Details")
                st.caption("All 10 fields below are compulsory to compute the predicted car price.")
            with fh_r:
                st.button("Fill Sample Car", on_click=fill_sample_car, args=(bundle,), width="stretch")

            car_options = bundle["catalog"]["car_labels"] + [CUSTOM_MODEL_OPTION]
            selected_car = st.selectbox(
                "Car Model Name *",
                options=car_options,
                index=None,
                placeholder="Search or select model (e.g. Maruti Swift, Audi A4)",
                key="val_car_select",
                on_change=on_car_model_change,
                args=(bundle,),
            )
            if selected_car == CUSTOM_MODEL_OPTION:
                car_model_name = st.text_input(
                    "Type Custom Car Model Name *",
                    placeholder="e.g. Tata Nexon or Kia Seltos",
                    key="val_custom_model",
                )
            else:
                car_model_name = selected_car or ""

            r1_c1, r1_c2 = st.columns(2)
            with r1_c1:
                year = st.number_input(
                    "Year of Manufacturing *",
                    min_value=1980,
                    max_value=2030,
                    value=None,
                    step=1,
                    placeholder="e.g. 2019",
                    key="val_year",
                )
            with r1_c2:
                km_driven = st.number_input(
                    "Kilometers Driven (km) *",
                    min_value=0,
                    value=None,
                    step=1000,
                    placeholder="e.g. 38000",
                    key="val_km_driven",
                )

            r2_c1, r2_c2 = st.columns(2)
            with r2_c1:
                fuel = st.selectbox(
                    "Fuel Type *",
                    options=["Petrol", "Diesel", "CNG", "LPG"],
                    index=None,
                    placeholder="Select Fuel Type",
                    key="val_fuel",
                )
            with r2_c2:
                transmission = st.selectbox(
                    "Transmission *",
                    options=["Manual", "Automatic"],
                    index=None,
                    placeholder="Select Transmission",
                    key="val_transmission",
                )

            r3_c1, r3_c2 = st.columns([1.8, 1])
            with r3_c1:
                mileage = st.number_input(
                    "Mileage *",
                    min_value=1.0,
                    value=None,
                    step=0.1,
                    placeholder="e.g. 23.4",
                    key="val_mileage",
                )
            with r3_c2:
                mileage_unit = st.selectbox("Mileage Unit *", options=["kmpl", "km/kg"], key="val_mileage_unit")

            r4_c1, r4_c2 = st.columns(2)
            with r4_c1:
                engine = st.number_input(
                    "Engine Capacity (CC) *",
                    min_value=100,
                    value=None,
                    step=50,
                    placeholder="e.g. 1248",
                    key="val_engine",
                )
            with r4_c2:
                max_power = st.number_input(
                    "Max Power (bhp) *",
                    min_value=10.0,
                    value=None,
                    step=1.0,
                    placeholder="e.g. 74",
                    key="val_max_power",
                )

            r5_c1, r5_c2 = st.columns([1.8, 1])
            with r5_c1:
                torque = st.number_input(
                    "Torque *",
                    min_value=10.0,
                    value=None,
                    step=1.0,
                    placeholder="e.g. 190",
                    key="val_torque",
                )
            with r5_c2:
                torque_unit = st.selectbox("Torque Unit *", options=["Nm", "kgm"], key="val_torque_unit")

            seats = st.number_input(
                "Number of Seats *",
                min_value=2,
                max_value=16,
                value=None,
                step=1,
                placeholder="e.g. 5",
                key="val_seats",
            )

            predict_clicked = st.button("Predict Car Resale Price", type="primary", width="stretch")
            if predict_clicked:
                payload = {
                    "car_model_name": car_model_name,
                    "year": year,
                    "km_driven": km_driven,
                    "fuel": fuel,
                    "transmission": transmission,
                    "mileage": mileage,
                    "mileage_unit": mileage_unit,
                    "engine": engine,
                    "max_power": max_power,
                    "torque": torque,
                    "torque_unit": torque_unit,
                    "seats": seats,
                }
                result, err, _ = predict_valuation(payload, bundle)
                if err:
                    st.error(err)
                else:
                    st.session_state["last_result"] = result

    # Right Column: Prediction Results & Depreciation Curve
    with result_col:
        with st.container(border=True):
            result = st.session_state.get("last_result")
            if not result:
                st.markdown(
                    """
                    <div style="text-align:center;padding:64px 16px;color:#64748B;">
                        <div style="font-size:2.6rem;margin-bottom:10px;">🚗</div>
                        <h3 style="color:#1E293B;margin-bottom:8px;">Your Car Valuation &amp; Depreciation Curve</h3>
                        <p>Fill all 10 compulsory vehicle details on the left and click
                        <strong>Predict Car Resale Price</strong> to see the estimated value and 5-year depreciation chart.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                pr = result["price_range"]
                st.markdown(
                    f"""
                    <div class="ao-price-banner">
                        <span class="ao-price-kicker">Estimated Resale Value</span>
                        <div class="ao-price-main">{html.escape(result["formatted_lakhs"])}</div>
                        <div class="ao-price-sub">Exact Estimated Price: {html.escape(result["formatted_price"])}</div>
                        <div class="ao-price-range">Estimated Range: {html.escape(pr["formatted_low"])} – {html.escape(pr["formatted_high"])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                v = result["resolved_vehicle"]
                pills = [
                    f"{v['brand']} {v['model']}",
                    f"{v['year']}",
                    f"{v['km_driven']:,} km",
                    v["fuel"],
                    v["transmission"],
                    f"{v['mileage_kmpl']} kmpl",
                    f"{int(v['engine_cc'])} CC",
                    f"{v['max_power_bhp']} bhp",
                    f"{v['torque_nm']} Nm",
                    f"{v['seats']} Seats",
                ]
                pills_html = "".join(f'<span class="ao-vpill">{html.escape(p)}</span>' for p in pills)
                st.markdown(f'<div style="margin-bottom:12px;">{pills_html}</div>', unsafe_allow_html=True)

                st.markdown("#### 5-Year Resale Depreciation Curve")
                st.caption("Projected resale trajectory assuming +10,000 km driven per year.")
                fig = render_depreciation_figure(result["depreciation_curve"])
                st.pyplot(fig, width="stretch")
                plt.close(fig)

                table_rows = "".join(
                    f"<tr>"
                    f"<td><strong>{html.escape(pt['label'])}</strong> ({pt['calendar_year']})</td>"
                    f"<td>{pt['estimated_km'] // 1000}k km</td>"
                    f"<td><strong>₹{pt['predicted_price'] / 100000:.2f}L</strong></td>"
                    f"<td>{pt['retained_pct']}%</td>"
                    f"</tr>"
                    for pt in result["depreciation_curve"]
                )
                st.markdown(
                    f"""
                    <table class="ao-dep-table">
                        <thead>
                            <tr>
                                <th>Year</th>
                                <th>Km</th>
                                <th>Value</th>
                                <th>Retained</th>
                            </tr>
                        </thead>
                        <tbody>{table_rows}</tbody>
                    </table>
                    """,
                    unsafe_allow_html=True,
                )


def main() -> None:
    inject_white_orange_styles()
    init_session_state()
    bundle = get_bundle()

    if st.session_state["user"] is None:
        render_auth_page(bundle)
    else:
        render_home_page(bundle)


if __name__ == "__main__":
    main()

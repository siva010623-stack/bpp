
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

# PAGE CONFIG
st.set_page_config(
    page_title="Royal Bike Predictor",
    page_icon="🏍️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# ROYAL CSS DESIGN
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080808, #171717);
    color: white;
}

.main .block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #D4AF37 !important;
}

p, label {
    color: #eeeeee !important;
}

[data-testid="stSelectbox"] label,
[data-testid="stNumberInput"] label {
    color: #D4AF37 !important;
    font-weight: bold;
}

[data-testid="stSelectbox"] div[data-baseweb="select"],
[data-testid="stNumberInput"] input {
    background-color: #242424;
    border-radius: 10px;
}

.stButton > button {
    background: linear-gradient(90deg, #B8860B, #FFD700);
    color: black;
    font-size: 18px;
    font-weight: bold;
    border: none;
    border-radius: 12px;
    padding: 14px;
    width: 100%;
}

.stButton > button:hover {
    background: #FFF0A0;
    color: black;
    border: 1px solid #D4AF37;
}

.royal-header {
    background: linear-gradient(120deg, #151515, #30240B);
    padding: 30px;
    border: 1px solid #B8860B;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
}

.royal-header h1 {
    font-size: 38px;
    color: #FFD700 !important;
}

.royal-header p {
    color: #E5C878 !important;
    font-size: 16px;
}

.royal-card {
    background: #191919;
    border: 1px solid #8B7025;
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 20px;
}

.price-card {
    background: linear-gradient(135deg, #30240B, #171717);
    border: 2px solid #D4AF37;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
}

.price-card h2 {
    color: #FFD700 !important;
    font-size: 38px;
}

div[data-testid="stMetric"] {
    background: #191919;
    border: 1px solid #8B7025;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# LOAD DATASET
@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "BIKE DETAILS.csv")


# LOAD MODEL
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "bike_price_model.pkl")


try:
    df = load_data()
    model = load_model()

except Exception as e:
    st.error(f"File Loading Error: {e}")
    st.stop()


# HEADER
st.markdown("""
<div class="royal-header">
    <h1>🏍️ ROYAL BIKE PREDICTION</h1>
    <p>PREMIUM MACHINE LEARNING PRICE ESTIMATION</p>
    <p>Discover the estimated value of your dream bike</p>
</div>
""", unsafe_allow_html=True)


# DETAILS SECTION
st.markdown("## 👑 ENTER YOUR BIKE DETAILS")

st.markdown("""
<div class="royal-card">
    <h3>✦ Bike Information</h3>
    <p>Enter the details below to estimate your bike's selling price.</p>
</div>
""", unsafe_allow_html=True)


col1, col2 = st.columns(2)

with col1:
    name = st.selectbox(
        "🏍️ Bike Name",
        sorted(df["name"].dropna().astype(str).unique())
    )

    year = st.number_input(
        "📅 Manufacturing Year",
        min_value=1980,
        max_value=2026,
        value=2020
    )

    seller_type = st.selectbox(
        "👤 Seller Type",
        sorted(df["seller_type"].dropna().astype(str).unique())
    )

with col2:
    owner = st.selectbox(
        "🔑 Previous Owner",
        sorted(df["owner"].dropna().astype(str).unique())
    )

    km_driven = st.number_input(
        "🛣️ KM Driven",
        min_value=0,
        value=10000
    )

    ex_showroom_price = st.number_input(
        "💰 Ex-showroom Price (₹)",
        min_value=0.0,
        value=100000.0
    )


st.divider()

# PREDICTION
if st.button("👑 PREDICT BIKE SELLING PRICE"):

    try:
        input_data = pd.DataFrame([{
            "name": name,
            "year": year,
            "seller_type": seller_type,
            "owner": owner,
            "km_driven": km_driven,
            "ex_showroom_price": ex_showroom_price
        }])

        # Encode categorical data only
        # when model is not a preprocessing Pipeline
        if not isinstance(model, Pipeline):

            for col in ["name", "seller_type", "owner"]:
                encoder = LabelEncoder()
                encoder.fit(
                    df[col].dropna().astype(str)
                )

                input_data[col] = encoder.transform(
                    input_data[col].astype(str)
                )

        # Match model feature order
        if hasattr(model, "feature_names_in_"):
            input_data = input_data[
                list(model.feature_names_in_)
            ]

        # Prediction
        prediction = model.predict(input_data)
        price = float(prediction[0])

        if price < 0:
            st.error("Model returned an invalid negative price.")
        else:
            st.success("✨ Prediction Completed Successfully!")

            st.markdown(f"""
            <div class="price-card">
                <p style="color:#D4AF37; font-size:20px;">
                    YOUR ESTIMATED BIKE SELLING PRICE
                </p>
                <h2>₹ {price:,.2f}</h2>
                <p style="color:#E5C878;">
                    ROYAL MACHINE LEARNING ESTIMATION
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.balloons()

    except Exception as e:
        st.error("Prediction Error!")
        st.exception(e)


# FOOTER
st.markdown("""
<br>
<hr style="border:1px solid #8B7025;">
<center>
<p style="color:#D4AF37;">
👑 ROYAL BIKE PREDICTION SYSTEM
</p>
<p style="color:gray;">
Powered by Machine Learning | Premium Edition
</p>
</center>
""", unsafe_allow_html=True)

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent
MODEL_PATH = FOLDER / "car_price_model.pkl"
DATA_PATH = FOLDER / "cardekho_dataset.csv"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, index_col=0)


st.title("Car Price Prediction")

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("car_price_model.pkl aur cardekho_dataset.csv ko app.py wale folder mein rakho.")
    st.stop()

model = load_model()
df = load_data()

brand = st.selectbox("Brand", sorted(df["brand"].unique()))
car_model = st.selectbox("Model", sorted(df[df["brand"] == brand]["model"].unique()))
cars = df[df["model"] == car_model]  # selected car ke options

vehicle_age = st.number_input("Car age (years)", min_value=0, max_value=30, value=5)
km_driven = st.number_input("Km driven", min_value=0, value=40000, step=1000)
seller_type = st.selectbox("Seller type", sorted(df["seller_type"].unique()))
fuel_type = st.selectbox("Fuel type", sorted(cars["fuel_type"].unique()))
transmission = st.selectbox("Transmission", sorted(cars["transmission_type"].unique()))
mileage = st.number_input("Mileage (kmpl)", value=float(cars["mileage"].median()))
engine = st.number_input("Engine (cc)", value=int(cars["engine"].median()))
max_power = st.number_input("Max power (bhp)", value=float(cars["max_power"].median()))
seats = st.number_input("Seats", min_value=2, max_value=10,
                        value=max(2, int(cars["seats"].median())))

if st.button("Predict price"):
    car = pd.DataFrame([{
        "vehicle_age": vehicle_age, "km_driven": km_driven, "mileage": mileage,
        "engine": engine, "max_power": max_power, "seats": seats,
        "brand": brand, "model": car_model, "seller_type": seller_type,
        "fuel_type": fuel_type, "transmission_type": transmission,
    }])
    price = model.predict(car)[0]
    st.success(f"Estimated selling price: Rs {price:,.0f}")

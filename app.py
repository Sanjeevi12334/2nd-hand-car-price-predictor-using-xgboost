import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load('model.pkl')

# Load dataset for dropdown values
df = pd.read_csv('cardekho_dataset.csv')

if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

# Title
st.title("🚗 Car Price Prediction App")

st.write("Enter vehicle details to predict selling price.")

# Dropdowns
brand = st.selectbox(
    "Select Brand",
    sorted(df['brand'].unique())
)

car_model = st.selectbox(
    "Select Model",
    sorted(df['model'].unique())
)

seller = st.selectbox(
    "Seller Type",
    sorted(df['seller_type'].unique())
)

fuel = st.selectbox(
    "Fuel Type",
    sorted(df['fuel_type'].unique())
)

trans = st.selectbox(
    "Transmission Type",
    sorted(df['transmission_type'].unique())
)

# Numerical Inputs
age = st.number_input(
    "Vehicle Age",
    min_value=0,
    max_value=30,
    value=5
)

km = st.number_input(
    "Kilometers Driven",
    min_value=0,
    value=50000
)

mileage = st.number_input(
    "Mileage",
    min_value=0.0,
    value=18.0
)

engine = st.number_input(
    "Engine CC",
    min_value=500,
    value=1200
)

power = st.number_input(
    "Max Power",
    min_value=10.0,
    value=80.0
)

seats = st.number_input(
    "Seats",
    min_value=2,
    max_value=10,
    value=5
)

# Predict Button
if st.button("Predict Price"):

    input_df = pd.DataFrame([{
        'brand': brand,
        'model': car_model,
        'vehicle_age': age,
        'km_driven': km,
        'seller_type': seller,
        'fuel_type': fuel,
        'transmission_type': trans,
        'mileage': mileage,
        'engine': engine,
        'max_power': power,
        'seats': seats
    }])

    prediction = model.predict(input_df)

    predicted_price = np.expm1(prediction)[0]

    st.success(
        f"Estimated Selling Price: ₹ {predicted_price:,.2f}"
    )
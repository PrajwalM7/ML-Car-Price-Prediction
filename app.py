import pandas as pd
import numpy as np
import pickle as pk
import streamlit as st

# Load trained model
model = pk.load(open('model.pkl', 'rb'))

# Page title
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>🚗 Car Price Prediction ML App</h1>
    <hr style='border: 1px solid #4CAF50;'>
    """,
    unsafe_allow_html=True
)

# Load dataset
cars_data = pd.read_csv('Cardetails.csv')

# Function to extract brand name
def get_brand_name(car_name):
    return car_name.split(' ')[0].strip()

cars_data['name'] = cars_data['name'].apply(get_brand_name)

# --- Input Section ---
st.subheader("Enter Car Details Below:")

col1, col2 = st.columns(2)

with col1:
    name = st.selectbox('Car Brand', cars_data['name'].unique())
    year = st.slider('Manufactured Year', 1994, 2024)
    km_driven = st.slider('Kilometers Driven', 0, 200000)
    fuel = st.selectbox('Fuel Type', cars_data['fuel'].unique())
    seller_type = st.selectbox('Seller Type', cars_data['seller_type'].unique())
    transmission = st.selectbox('Transmission Type', cars_data['transmission'].unique())

with col2:
    owner = st.selectbox('Owner Type', cars_data['owner'].unique())
    mileage = st.slider('Mileage (km/l)', 10, 40)
    engine = st.slider('Engine Capacity (CC)', 700, 5000)
    max_power = st.slider('Max Power (BHP)', 0, 200)
    seats = st.selectbox('Number of Seats', [2, 4, 5, 6, 7, 8, 9, 10])

# --- Prediction Section ---
if st.button("Predict Price 💰"):
    # Create DataFrame for model input
    input_data_model = pd.DataFrame(
        [[name, year, km_driven, fuel, seller_type, transmission, owner, mileage, engine, max_power, seats]],
        columns=['name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission',
                 'owner', 'mileage', 'engine', 'max_power', 'seats']
    )

    # Encode categorical variables
    input_data_model['owner'].replace(
        ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'],
        [1, 2, 3, 4, 5],
        inplace=True
    )
    input_data_model['fuel'].replace(
        ['Diesel', 'Petrol', 'LPG', 'CNG'],
        [1, 2, 3, 4],
        inplace=True
    )
    input_data_model['seller_type'].replace(
        ['Individual', 'Dealer', 'Trustmark Dealer'],
        [1, 2, 3],
        inplace=True
    )
    input_data_model['transmission'].replace(
        ['Manual', 'Automatic'],
        [1, 2],
        inplace=True
    )
    input_data_model['name'].replace(
        ['Maruti', 'Skoda', 'Honda', 'Hyundai', 'Toyota', 'Ford', 'Renault', 'Mahindra', 'Tata',
         'Chevrolet', 'Datsun', 'Jeep', 'Mercedes-Benz', 'Mitsubishi', 'Audi', 'Volkswagen', 'BMW',
         'Nissan', 'Lexus', 'Jaguar', 'Land', 'MG', 'Volvo', 'Daewoo', 'Kia', 'Fiat', 'Force',
         'Ambassador', 'Ashok', 'Isuzu', 'Opel'],
        list(range(1, 32)),
        inplace=True
    )

    # Make prediction
    car_price = model.predict(input_data_model)
    predicted_price = max(0, round(car_price[0], 2))  # Prevent negative prices

    # Display result
    st.success(f"### 💰 Predicted Car Price: ₹ {predicted_price}")
    st.balloons()

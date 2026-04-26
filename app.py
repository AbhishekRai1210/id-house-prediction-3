import pickle
import pandas as pd
import streamlit as st

# Load saved files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.title("House Price Prediction App")

st.write("Enter house details to predict the price.")

# Input fields
Square_Footage = st.number_input("Square Footage", min_value=0.0, value=1500.0)
Num_Bedrooms = st.number_input("Number of Bedrooms", min_value=0, value=3)
Num_Bathrooms = st.number_input("Number of Bathrooms", min_value=0, value=2)
Year_Built = st.number_input("Year Built", min_value=1800, max_value=2026, value=2000)
Lot_Size = st.number_input("Lot Size", min_value=0.0, value=5000.0)
Garage_Size = st.number_input("Garage Size", min_value=0, value=1)
Neighborhood_Quality = st.number_input(
    "Neighborhood Quality",
    min_value=1,
    max_value=10,
    value=5
)

# Create dataframe
input_data = pd.DataFrame({
    "Square_Footage": [Square_Footage],
    "Num_Bedrooms": [Num_Bedrooms],
    "Num_Bathrooms": [Num_Bathrooms],
    "Year_Built": [Year_Built],
    "Lot_Size": [Lot_Size],
    "Garage_Size": [Garage_Size],
    "Neighborhood_Quality": [Neighborhood_Quality]
})

# Arrange columns correctly
input_data = input_data[columns]

# Predict
if st.button("Predict Price"):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.success(f"Predicted House Price: ${prediction:,.2f}")
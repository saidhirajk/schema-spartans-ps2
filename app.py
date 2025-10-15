import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the trained model and dataset
model = pickle.load(open("rf_model.pkl", "rb"))
df = pd.read_csv("mock_material_data.csv")

st.set_page_config(page_title="Material Demand Forecasting", layout="centered")

st.title("⚡ Material Demand Forecasting - POWERGRID")
st.caption("Predict future material requirements using AI/ML")

# Input form
region = st.selectbox("Select Region", ['North', 'South', 'East', 'West'])
project_type = st.selectbox("Project Type", ['Substation', 'Overhead Line', 'Underground Cable'])
material_type = st.selectbox("Material Type", ['Steel', 'Copper', 'Transformer'])
budget = st.number_input("Budget (Cr)", min_value=1.0, max_value=100.0, value=10.0)
historical_demand = st.number_input("Historical Demand (Units)", min_value=10, max_value=1000, value=100)
season = st.slider("Season (Month)", 1, 12, 1)

# Encode categorical inputs
region_map = {'North': 0, 'South': 1, 'East': 2, 'West': 3}
project_type_map = {'Substation': 0, 'Overhead Line': 1, 'Underground Cable': 2}
material_type_map = {'Steel': 0, 'Copper': 1, 'Transformer': 2}

input_features = np.array([
    [region_map[region], project_type_map[project_type],
     material_type_map[material_type], budget, historical_demand, season]
])

if st.button("🔮 Predict Demand"):
    predicted_demand = model.predict(input_features)[0]
    st.success(f"Predicted Material Demand: {int(predicted_demand)} Units")

# Optional features
st.subheader("📊 Sample Dataset")
st.dataframe(df.head(10))

st.bar_chart(df.groupby('Region')['Predicted_Demand'].mean())
st.caption("Average Predicted Demand by Region")

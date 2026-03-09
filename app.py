import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load the saved model and scaler (These must be in the same folder)
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
except:
    st.error("Model files not found. Please ensure model.pkl and scaler.pkl are in the same folder.")

# 2. Page Styling
st.set_page_config(page_title="Concrete Strength Predictor", layout="centered")
st.title("🏗️ Concrete Compressive Strength Predictor")
st.write("""
This app predicts the **Compressive Strength (MPa)** of concrete based on its composition. 
Useful for civil engineers to perform real-time quality checks!
""")

st.divider()

# 3. Sidebar for Input Parameters
st.sidebar.header("🔧 Concrete Mix Design")

def user_input_features():
    cement = st.sidebar.slider('Cement (kg/m³)', 100.0, 550.0, 280.0)
    slag = st.sidebar.slider('Blast Furnace Slag (kg/m³)', 0.0, 360.0, 70.0)
    ash = st.sidebar.slider('Fly Ash (kg/m³)', 0.0, 200.0, 50.0)
    water = st.sidebar.slider('Water (kg/m³)', 120.0, 250.0, 180.0)
    superplasticizer = st.sidebar.slider('Superplasticizer (kg/m³)', 0.0, 32.0, 6.0)
    coarse_agg = st.sidebar.slider('Coarse Aggregate (kg/m³)', 700.0, 1150.0, 950.0)
    fine_agg = st.sidebar.slider('Fine Aggregate (kg/m³)', 500.0, 1000.0, 750.0)
    age = st.sidebar.slider('Age of Curing (Days)', 1, 365, 28)
    
    data = {
        'cement': cement, 
        'slag': slag, 
        'ash': ash, 
        'water': water,
        'superplastic': superplasticizer, 
        'coarse_agg': coarse_agg,
        'fine_agg': fine_agg, 
        'age': age
    }
    return pd.DataFrame(data, index=[0])

# Store the inputs in a dataframe
input_df = user_input_features()

# 4. Main Panel - Display Inputs and Prediction
st.subheader("Current Mix Proportions")
st.write(input_df)

if st.button("🚀 Calculate Strength (MPa)"):
    # Apply the same scaling used in training
    scaled_input = scaler.transform(input_df)
    
    # Generate prediction
    prediction = model.predict(scaled_input)
    
    # Display Result
    st.metric(label="Predicted Compressive Strength", value=f"{prediction[0]:.2f} MPa")
    
    # Engineering Contextual Interpretation
    if prediction[0] < 20:
        st.warning("⚠️ **Low Strength:** Generally suitable for non-structural work (e.g., sidewalks).")
    elif 20 <= prediction[0] < 40:
        st.success("✅ **Standard Structural Strength:** Suitable for most reinforced concrete buildings.")
    else:
        st.balloons()
        st.info("💪 **High-Performance Concrete:** Suitable for bridges and high-rise structures.")

st.divider()
st.caption("Developed for Civil Engineering ML Project - 2024")
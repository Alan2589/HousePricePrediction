import streamlit as st
import pandas as pd
import joblib

# Cargar modelo entrenado
model = joblib.load("models/house_price_model.pkl")

st.title("🏠 Predicción de precios de casas - Ames Housing")

st.write("Ingresa las características de la casa:")

grlivarea = st.number_input("Área habitable en pies²", min_value=500, max_value=6000, value=1500)
overallqual = st.slider("Calidad general (1-10)", 1, 10, 5)
garagecars = st.slider("Número de autos en el garage", 0, 4, 2)
totalbsmt = st.number_input("Área del sótano en pies²", min_value=0, max_value=3000, value=800)
fullbath = st.slider("Número de baños completos", 0, 4, 2)

input_data = pd.DataFrame({
    "GrLivArea": [grlivarea],
    "OverallQual": [overallqual],
    "GarageCars": [garagecars],
    "TotalBsmtSF": [totalbsmt],
    "FullBath": [fullbath]
})

predicted_price = model.predict(input_data)[0]
st.success(f"💰 Precio estimado: ${predicted_price:,.0f}")

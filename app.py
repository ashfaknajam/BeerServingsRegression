import streamlit as st
import joblib
from PIL import Image

# Load Model
model = joblib.load("model.pkl")

# Page title
st.set_page_config(page_title="Beer Prediction")

st.title("🍺 Beer Servings Prediction App")

st.write("Welcome! Predict Total Litres of Pure Alcohol.")

# Welcome image
image = Image.open("welcome.jpg")
st.image(image, use_container_width=True)

st.write("Enter Beer Servings")

beer = st.number_input(
    "Beer Servings",
    min_value=0,
    max_value=500,
    value=100
)

if st.button("Predict"):

    prediction = model.predict([[beer]])

    st.success(
        f"Predicted Total Litres of Pure Alcohol: {prediction[0]:.2f}"
    )
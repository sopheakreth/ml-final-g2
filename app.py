"""Streamlit demo for the Cambodia crop yield model.

The crop list shown in the form is read from the SQLite database
(crop_yield.db, built by db.py) rather than hardcoded or read from the
raw CSV directly.
"""

import os

# Works around a known macOS crash (duplicate OpenMP runtime) that can
# segfault Streamlit when it loads numpy/scikit-learn in its script thread.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import joblib
import pandas as pd
import streamlit as st

from db import DB_PATH, build_database, get_crop_list
from main import MODEL_PATH

st.set_page_config(page_title="Cambodia Crop Yield Predictor", page_icon="🌾")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"No trained model found at '{MODEL_PATH}'. Run `python main.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_crops():
    if not os.path.exists(DB_PATH):
        build_database()
    return get_crop_list()


st.title("🌾 Cambodia Crop Yield Predictor")
st.write(
    "Predicts crop yield (kg/ha) using a Linear Regression model trained on "
    "FAOSTAT data. The crop list below is loaded from a SQLite database "
    f"(`{DB_PATH}`)."
)

artifact = load_model()
model = artifact["model"]
scaler = artifact["scaler"]
feature_columns = artifact["feature_columns"]

crops = load_crops()

with st.form("prediction_form"):
    crop = st.selectbox("Crop", crops)
    yield_prev = st.number_input("Previous year's yield (kg/ha)", min_value=0.0, value=2000.0, step=100.0)
    yield_prev2 = st.number_input("Yield two years ago (kg/ha)", min_value=0.0, value=2000.0, step=100.0)
    submitted = st.form_submit_button("Predict yield")

if submitted:
    row = pd.DataFrame([[0] * len(feature_columns)], columns=feature_columns)
    row["Yield_prev"] = yield_prev
    row["Yield_prev2"] = yield_prev2
    crop_col = f"crop_{crop}"
    if crop_col in row.columns:
        row[crop_col] = 1

    scaled = scaler.transform(row)
    prediction = model.predict(scaled)[0]
    st.success(f"Predicted yield for **{crop}**: **{prediction:,.2f} kg/ha**")

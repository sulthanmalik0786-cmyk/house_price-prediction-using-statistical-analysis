"""House Price Prediction - interactive Data Science application.

Run with:   streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="House Price Lab", page_icon="🏠", layout="wide")

from app_modules import (about, classification_lab, dashboard, data_explorer, linalg_calculus,  # noqa: E402
                         price_prediction, probability_lab, regression_lab, statistics_lab)

PAGES = {
    "Dashboard": dashboard,
    "Statistics Lab": statistics_lab,
    "Probability Lab": probability_lab,
    "Linear Algebra and Calculus": linalg_calculus,
    "Correlation and Regression": regression_lab,
    "Price Prediction": price_prediction,
    "Classification": classification_lab,
    "Data Explorer": data_explorer,
    "About": about,
}


def main():
    st.sidebar.title("🏠 House Price Lab")
    page = st.sidebar.radio("Module", list(PAGES))
    st.sidebar.divider()
    PAGES[page].render()
    st.sidebar.caption("Synthetic data. For learning only.")


if __name__ == "__main__":
    main()

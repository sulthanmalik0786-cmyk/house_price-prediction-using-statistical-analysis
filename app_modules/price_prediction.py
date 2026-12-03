"""Machine-learning price prediction (regression)."""
import pandas as pd
import streamlit as st
from . import engine as E
from .common import data, regressors, show, plt, BLUE, ORANGE, RED, lakhs


def house_inputs(key=""):
    c = st.columns(3)
    area = c[0].slider("Area (sq ft)", 400, 3000, 1400, 10, key=key + "a"); bed = c[1].slider("Bedrooms", 1, 5, 3, key=key + "b")
    bath = c[2].slider("Bathrooms", 1, 4, 2, key=key + "c"); age = c[0].slider("Age (years)", 0, 40, 10, key=key + "d")
    dist = c[1].slider("Distance to city (km)", 0.5, 40.0, 8.0, 0.5, key=key + "e"); rate = c[2].slider("Neighbourhood rating", 1, 10, 6, key=key + "f")
    park = c[0].slider("Parking spaces", 0, 3, 1, key=key + "g"); loc = c[1].radio("Location", E.LOCATIONS, 1, horizontal=True, key=key + "h")
    furn = c[2].radio("Furnishing", E.FURNISHING, 0, key=key + "i")
    return E.house_row(area, bed, bath, age, dist, rate, park, loc, furn)


def render():
    st.header("Price Prediction (regression)")
    models, table, (ytest, preds) = regressors()
    row = house_inputs("pp")
    out = E.predict_price(models, row)
    best = "Multiple Linear Regression"; rmse = table.loc[best, "RMSE"]
    st.subheader(f"Estimated price: {lakhs(out[best])}")
    st.write(f"Typical error of this model is about **{lakhs(rmse)}**, so the price is likely between **{out[best] - rmse:.1f}** and **{out[best] + rmse:.1f}** lakhs.")
    st.dataframe(pd.DataFrame({"Predicted price (lakhs)": out}).round(1))
    st.subheader("Model comparison on the 150 test houses")
    st.dataframe(table.round(3))
    pick = st.selectbox("Actual vs predicted for", list(models))
    fig, ax = plt.subplots(figsize=(5, 4)); ax.scatter(ytest, preds[pick], s=10, color=BLUE); lim = [ytest.min(), ytest.max()]; ax.plot(lim, lim, color=RED)
    ax.set(xlabel="Actual", ylabel="Predicted", title=pick); show(fig)
    st.caption("Linear regression wins because this synthetic data follows a linear pricing rule. Estimates are for learning only.")

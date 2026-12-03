"""Correlation and Regression."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from . import engine as E
from .common import data, show, plt, sns, BLUE, ORANGE, RED, GREY


def render():
    df = data()
    st.header("Correlation and Regression")
    t1, t2, t3 = st.tabs(["Correlation", "Simple regression", "Multiple regression"])
    with t1:
        method = st.radio("Method", ["Pearson", "Spearman"], horizontal=True)
        P, S = E.correlations(df)
        fig, ax = plt.subplots(figsize=(7, 5)); sns.heatmap(P if method == "Pearson" else S, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right"); show(fig)
        a, b = st.columns(2); x = a.selectbox("Variable X", E.NUMERIC, 0); y = b.selectbox("Variable Y", E.NUMERIC + [E.TARGET], len(E.NUMERIC))
        if x == y: st.warning("Choose two different variables."); return
        ps = E.pair_stats(df, x, y); st.dataframe(pd.DataFrame({"value": ps}).round(5))
        st.caption("Correlation measures how two variables move together; it does not prove that one causes the other.")
    with t2:
        col = st.selectbox("Predictor", E.NUMERIC, 0, key="slr")
        res, fit = E.simple_regression(df, col)
        c = st.columns(3); c[0].metric("Slope", f"{res.slope:.4f}"); c[1].metric("Intercept", f"{res.intercept:.2f}"); c[2].metric("R squared", f"{res.rvalue ** 2:.3f}")
        fig, ax = plt.subplots(figsize=(6, 3.4)); ax.scatter(df[col], df.Price_Lakhs, s=8, color=BLUE, alpha=.6)
        xs = np.linspace(df[col].min(), df[col].max(), 50); ax.plot(xs, res.intercept + res.slope * xs, color=ORANGE); ax.set(xlabel=col, ylabel="Price (lakhs)", title="Price = b0 + b1 x"); show(fig)
        st.write(f"Each extra unit of **{col}** changes the price by **{res.slope:.3f} lakhs** on average (p = {res.pvalue:.2e}).")
    with t3:
        table, r2, adj, v, fit = E.multiple_regression(df)
        c = st.columns(2); c[0].metric("R squared", f"{r2:.3f}"); c[1].metric("Adjusted R squared", f"{adj:.3f}")
        st.dataframe(table.round(4), hide_index=True)
        st.write("**Variance Inflation Factors** (above about 5 signals multicollinearity)")
        st.dataframe(pd.DataFrame({"VIF": v}).round(2).T)
        resid = df.Price_Lakhs.to_numpy() - fit
        a, b, c3 = st.columns(3)
        with a:
            fig, ax = plt.subplots(figsize=(4, 3.2)); ax.scatter(fit, df.Price_Lakhs, s=6, color=BLUE); lim = [fit.min(), fit.max()]; ax.plot(lim, lim, color=RED); ax.set(title="Actual vs predicted"); show(fig)
        with b:
            fig, ax = plt.subplots(figsize=(4, 3.2)); ax.scatter(fit, resid, s=6, color=BLUE); ax.axhline(0, color=RED); ax.set(title="Residuals vs predicted"); show(fig)
        with c3:
            fig, ax = plt.subplots(figsize=(4, 3.2)); stats.probplot(resid, plot=ax); ax.set(title="Q-Q plot of residuals"); show(fig)
        st.caption("Residual = actual - predicted. Random scatter around zero and a straight Q-Q line mean the model is well behaved.")

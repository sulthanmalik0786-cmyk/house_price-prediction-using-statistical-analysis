"""Statistics Lab: descriptive + inferential statistics."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from . import engine as E
from .common import data, show, plt, BLUE, ORANGE, RED, GREY


def render():
    df = data()
    st.header("Statistics Lab")
    t1, t2, t3, t4 = st.tabs(["Descriptive", "Sampling and CLT", "Confidence interval", "Hypothesis tests"])

    with t1:
        col = st.selectbox("Variable", E.NUMERIC + [E.TARGET], index=len(E.NUMERIC))
        d = E.describe(df[col])
        st.dataframe(pd.DataFrame({"value": d}).round(3))
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3)); ax.hist(df[col], bins=30, color=BLUE)
            ax.axvline(d["mean"], color=ORANGE, label="mean"); ax.axvline(d["median"], color=RED, ls="--", label="median")
            ax.legend(); ax.set(title=f"Distribution of {col}"); show(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3)); ax.boxplot(df[col]); ax.set(title="Box plot (outliers as dots)"); show(fig)
        st.info("If the mean is larger than the median the data is right-skewed (skewness above 0).")

    with t2:
        st.write("**Simple random vs stratified sampling** (mean price estimate of a sample against the true mean).")
        n = st.slider("Sample size", 20, 500, 100, 10)
        seed_rows = []
        for s in range(8):
            srs, strat = E.sampling_compare(df, n, seed=s)
            seed_rows.append({"repeat": s + 1, "SRS mean": srs, "Stratified mean": strat})
        r = pd.DataFrame(seed_rows)
        st.dataframe(r.round(2), hide_index=True)
        st.write(f"True population mean: **{df.Price_Lakhs.mean():.2f}**.  Spread of SRS means: {r['SRS mean'].std():.2f}; "
                 f"of stratified means: {r['Stratified mean'].std():.2f}.")
        st.divider(); st.write("**Central Limit Theorem:** the averages of many samples form a bell curve, even if the data is skewed.")
        n2 = st.slider("Size of each sample (n)", 2, 200, 30); reps = st.slider("Number of samples", 100, 3000, 1000, 100)
        m = E.sample_means(df.Price_Lakhs, n2, reps)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3)); ax.hist(df.Price_Lakhs, bins=30, color=GREY); ax.set(title="Population (prices)"); show(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3)); ax.hist(m, bins=30, color=BLUE, density=True)
            xs = np.linspace(m.min(), m.max(), 200)
            ax.plot(xs, stats.norm.pdf(xs, df.Price_Lakhs.mean(), df.Price_Lakhs.std() / np.sqrt(n2)), color=ORANGE, label="CLT normal")
            ax.legend(); ax.set(title=f"Means of {reps} samples (n={n2})"); show(fig)
        st.write(f"Standard error (theory) = std / sqrt(n) = **{df.Price_Lakhs.std() / np.sqrt(n2):.2f}**; observed spread of the sample means = **{m.std():.2f}**.")

    with t3:
        level = st.select_slider("Confidence level", [0.80, 0.90, 0.95, 0.99], value=0.95)
        n = st.slider("Sample size ", 10, 500, 60)
        s = df.Price_Lakhs.sample(n, random_state=E.SEED)
        lo, hi, se = E.confidence_interval(s, level)
        st.success(f"Mean = {s.mean():.2f}, standard error = {se:.2f}, **{int(level * 100)}% CI = [{lo:.2f}, {hi:.2f}]**")
        st.caption(f"The true mean is {df.Price_Lakhs.mean():.2f}. A wider confidence level gives a wider interval.")

    with t4:
        test = st.radio("Test", ["Welch t-test", "Mann-Whitney U", "ANOVA (3 locations)"], horizontal=True)
        a_loc = b_loc = None
        if test != "ANOVA (3 locations)":
            c1, c2 = st.columns(2)
            a_loc = c1.selectbox("Group A", E.LOCATIONS, index=2); b_loc = c2.selectbox("Group B", E.LOCATIONS, index=1)
            if a_loc == b_loc: st.warning("Choose two different locations."); return
        var = st.selectbox("Variable to compare", [E.TARGET, "Area_sqft"])
        alpha = st.select_slider("Significance level", [0.01, 0.05, 0.10], value=0.05)
        stat, p, eff, h0 = E.hypothesis_test(df, test.split(" (")[0], a_loc, b_loc, var)
        st.write(h0)
        c = st.columns(3); c[0].metric("Statistic", f"{stat:.3f}"); c[1].metric("p-value", f"{p:.2e}")
        if eff is not None: c[2].metric("Cohen's d", f"{eff:.2f}")
        (st.success if p < alpha else st.info)(
            f"p {'<' if p < alpha else '>='} {alpha}: " + ("reject H0 - the difference is statistically significant." if p < alpha
                                                          else "fail to reject H0 - the difference could be due to chance."))

"""Probability Lab."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from . import engine as E
from .common import data, show, plt, BLUE, ORANGE, RED, GREY


def render():
    df = data()
    st.header("Probability Lab")
    t1, t2, t3, t4 = st.tabs(["Conditional probability", "Bayes' theorem", "Distributions", "Law of Large Numbers"])

    with t1:
        thr = st.slider("'High price' means above (lakhs)", 50, 150, int(E.HIGH_PRICE))
        col = st.selectbox("Condition on", ["Location_Type", "Furnishing"])
        val = st.selectbox("Value", sorted(df[col].unique()))
        p = E.conditional_prob(df, col, val, thr)
        st.dataframe(pd.DataFrame({"probability": p}).round(4))
        st.latex(r"P(A\mid B)=\frac{P(A\cap B)}{P(B)}")
        st.write(f"Knowing the house is **{val}** changes the chance of a high price from {p['P(High)']:.1%} to **{p['P(High | Condition)']:.1%}**.")
        ind = abs(p["P(High and Condition)"] - p["P(High)"] * p["P(Condition)"]) < 0.01
        st.caption("The two events look independent." if ind else "The events are NOT independent: P(A and B) differs from P(A) x P(B).")

    with t2:
        st.write("A simple screening example: a model flags a house as 'high priced'.")
        prior = st.slider("Prior P(High)", 0.01, 0.99, float(round((df.Price_Lakhs > E.HIGH_PRICE).mean(), 2)))
        sens = st.slider("P(flag | High)  (sensitivity)", 0.5, 1.0, 0.9); fpr = st.slider("P(flag | not High)  (false alarm)", 0.0, 0.5, 0.1)
        post = E.bayes(prior, sens, fpr)
        st.latex(r"P(H\mid E)=\frac{P(E\mid H)P(H)}{P(E\mid H)P(H)+P(E\mid \neg H)P(\neg H)}")
        st.metric("Posterior P(High | flagged)", f"{post:.1%}", f"{(post - prior) * 100:+.1f} points vs prior")

    with t3:
        dist = st.radio("Distribution", ["Binomial", "Poisson", "Normal (price)"], horizontal=True)
        fig, ax = plt.subplots(figsize=(6, 3.2))
        if dist == "Binomial":
            n = st.slider("n (houses checked)", 5, 60, 20); p = float((df.Price_Lakhs > E.HIGH_PRICE).mean())
            k = np.arange(0, n + 1); ax.bar(k, stats.binom.pmf(k, n, p), color=BLUE)
            st.write(f"p = P(high price) = {p:.3f}. Expected value = n p = **{n * p:.2f}**, variance = n p (1-p) = **{n * p * (1 - p):.2f}**")
            ax.set(title="Number of high-priced houses among n", xlabel="k")
        elif dist == "Poisson":
            lam = st.slider("Average count per period (lambda)", 0.5, 20.0, 4.0, 0.5); k = np.arange(0, int(lam * 3) + 6)
            ax.bar(k, stats.poisson.pmf(k, lam), color=ORANGE); st.write(f"Mean = variance = **{lam}**")
            ax.set(title="Poisson probability mass function", xlabel="k")
        else:
            mu, sd = df.Price_Lakhs.mean(), df.Price_Lakhs.std()
            lo, hi = st.slider("Price band (lakhs)", float(df.Price_Lakhs.min()), float(df.Price_Lakhs.max()), (80.0, 110.0))
            xs = np.linspace(df.Price_Lakhs.min(), df.Price_Lakhs.max(), 300)
            ax.hist(df.Price_Lakhs, bins=30, density=True, color=GREY, alpha=.5); ax.plot(xs, stats.norm.pdf(xs, mu, sd), color=BLUE)
            m = (xs >= lo) & (xs <= hi); ax.fill_between(xs[m], stats.norm.pdf(xs[m], mu, sd), color=ORANGE, alpha=.6)
            st.write(f"Normal model (mean {mu:.1f}, sd {sd:.1f}): P({lo:.0f} <= price <= {hi:.0f}) = **{stats.norm.cdf(hi, mu, sd) - stats.norm.cdf(lo, mu, sd):.1%}**; "
                     f"actual share in the data = **{df.Price_Lakhs.between(lo, hi).mean():.1%}**")
            ax.set(title="Price with fitted normal curve")
        show(fig)

    with t4:
        p = st.slider("True probability p", 0.05, 0.95, 0.5); n = st.slider("Number of trials", 100, 5000, 2000, 100)
        runs = [E.lln(p, n, seed=s) for s in range(5)]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for r in runs: ax.plot(r, lw=1)
        ax.axhline(p, color=RED, ls="--"); ax.set(title="Running proportion settles near p", xlabel="trials", ylabel="proportion"); show(fig)

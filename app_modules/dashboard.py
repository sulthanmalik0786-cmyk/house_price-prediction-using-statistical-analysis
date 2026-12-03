"""Dashboard: summary numbers and charts with sidebar filters."""
import streamlit as st
from . import engine as E
from .common import data, show, plt, sns, BLUE, ORANGE, GREEN


def render():
    df = data()
    st.header("House Price Dashboard")
    st.sidebar.subheader("Dashboard filters")
    locs = st.sidebar.multiselect("Location", E.LOCATIONS, default=E.LOCATIONS)
    lo, hi = float(df.Price_Lakhs.min()), float(df.Price_Lakhs.max())
    pr = st.sidebar.slider("Price range (lakhs)", lo, hi, (lo, hi))
    d = df[df.Location_Type.isin(locs) & df.Price_Lakhs.between(*pr)]
    if d.empty:
        st.warning("No houses match the filters."); return
    c = st.columns(5)
    c[0].metric("Houses", f"{len(d):,}"); c[1].metric("Average price", f"{d.Price_Lakhs.mean():.1f} L")
    c[2].metric("Median price", f"{d.Price_Lakhs.median():.1f} L"); c[3].metric("Average area", f"{d.Area_sqft.mean():,.0f} sqft")
    c[4].metric("Average age", f"{d.Age_years.mean():.1f} yrs")

    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(5, 3.2)); ax.hist(d.Price_Lakhs, bins=30, color=BLUE)
        ax.axvline(d.Price_Lakhs.mean(), color=ORANGE, ls="--", label="mean"); ax.legend()
        ax.set(title="Price distribution", xlabel="Price (lakhs)"); show(fig)
    with b:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.scatterplot(data=d, x="Area_sqft", y="Price_Lakhs", hue="Location_Type", s=14, ax=ax)
        ax.set(title="Area vs price"); show(fig)
    a, b = st.columns(2)
    with a:
        g = d.groupby("Location_Type").Price_Lakhs.mean().reindex([l for l in E.LOCATIONS if l in set(d.Location_Type)])
        fig, ax = plt.subplots(figsize=(5, 3)); ax.bar(g.index, g.values, color=[GREEN, ORANGE, BLUE][:len(g)])
        ax.set(title="Average price by location", ylabel="lakhs"); show(fig)
    with b:
        g = d.groupby("Furnishing").Price_Lakhs.mean().reindex([f for f in E.FURNISHING if f in set(d.Furnishing)])
        fig, ax = plt.subplots(figsize=(5, 3)); ax.bar(g.index, g.values, color=BLUE)
        ax.set(title="Average price by furnishing", ylabel="lakhs"); show(fig)
    st.subheader("Top 10 most expensive houses")
    st.dataframe(d.sort_values("Price_Lakhs", ascending=False).head(10), hide_index=True)

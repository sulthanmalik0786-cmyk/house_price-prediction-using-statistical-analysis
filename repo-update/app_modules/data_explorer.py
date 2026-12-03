"""Data Explorer."""
import streamlit as st
from . import engine as E
from .common import data


def render():
    df = data()
    st.header("Data Explorer")
    c = st.columns(3)
    locs = c[0].multiselect("Location", E.LOCATIONS, E.LOCATIONS); furn = c[1].multiselect("Furnishing", E.FURNISHING, E.FURNISHING)
    beds = c[2].multiselect("Bedrooms", sorted(df.Bedrooms.unique()), sorted(df.Bedrooms.unique()))
    a, b = st.columns(2)
    area = a.slider("Area (sq ft)", int(df.Area_sqft.min()), int(df.Area_sqft.max()), (int(df.Area_sqft.min()), int(df.Area_sqft.max())))
    price = b.slider("Price (lakhs)", float(df.Price_Lakhs.min()), float(df.Price_Lakhs.max()), (float(df.Price_Lakhs.min()), float(df.Price_Lakhs.max())))
    d = df[df.Location_Type.isin(locs) & df.Furnishing.isin(furn) & df.Bedrooms.isin(beds) & df.Area_sqft.between(*area) & df.Price_Lakhs.between(*price)]
    sort = st.selectbox("Sort by", list(df.columns), list(df.columns).index("Price_Lakhs")); asc = st.checkbox("Ascending", False)
    st.write(f"**{len(d):,}** of {len(df):,} houses")
    st.dataframe(d.sort_values(sort, ascending=asc), hide_index=True)
    st.download_button("Download filtered CSV", d.to_csv(index=False).encode(), "filtered_houses.csv", "text/csv")
    st.subheader("Column summary"); st.dataframe(d.describe(include="all").T)

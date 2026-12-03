"""Shared Streamlit helpers: cached data/model loading, plot helper, styling."""
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from . import engine as E

sns.set_theme(style="whitegrid", font_scale=0.85)
BLUE, ORANGE, GREEN, RED, GREY = "#22608F", "#E07B1F", "#2E8B57", "#C0392B", "#6B7280"


@st.cache_data
def data():
    return E.load_data()


@st.cache_resource
def regressors():
    return E.train_regressors(data())


@st.cache_resource
def classifier(name, key=""):
    return E.train_classifier(data(), name)


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def lakhs(v):
    return f"Rs {v:,.1f} lakhs"


def note(text):
    st.caption(text)

"""About page."""
import streamlit as st


def render():
    st.header("About this project")
    st.write("**House Price Prediction using Statistical Analysis and Machine Learning** is an interactive Data Science application. "
             "It explores a dataset of 1,000 houses with statistics, probability, linear algebra, calculus, correlation, regression and classification.")
    st.warning("The dataset is synthetic (generated from a pricing rule with 6% random noise, plus duplicates and missing values added for cleaning practice). "
               "Prices are estimates for learning, not valuations of real property.")
    st.markdown("""
**Modules**
- Dashboard: summary and charts with filters
- Statistics Lab: descriptive statistics, sampling, CLT, confidence intervals, hypothesis tests
- Probability Lab: conditional probability, Bayes' theorem, distributions, Law of Large Numbers
- Linear Algebra and Calculus: matrices, PCA, SVD, derivatives, gradient descent
- Correlation and Regression: Pearson, Spearman, simple and multiple regression, residuals
- Price Prediction: regression models with an estimated price range
- Classification: seven algorithms, confusion matrix, ROC, calibration measures
- Data Explorer: filter, sort and download the data
""")

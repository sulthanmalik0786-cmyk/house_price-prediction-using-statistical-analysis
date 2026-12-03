"""Classification: Budget / Mid-range / Premium."""
import numpy as np
import pandas as pd
import streamlit as st
from . import engine as E
from .common import data, classifier, show, plt, BLUE, ORANGE, GREEN, RED
from .price_prediction import house_inputs


def render():
    df = data()
    st.header("Classification: Budget / Mid-range / Premium")
    cuts = E.class_cutoffs(df)
    st.write(f"Classes use the 33rd and 67th percentile of training prices: **Budget** below {cuts[0]:.1f}, **Mid-range** {cuts[0]:.1f} to {cuts[1]:.1f}, **Premium** above {cuts[1]:.1f} lakhs.")
    name = st.selectbox("Algorithm", E.CLASSIFIER_NAMES)
    r = classifier(name)
    c = st.columns(5)
    for col, (k, v) in zip(c, [("Accuracy", r["accuracy"]), ("Precision", r["precision"]), ("Recall", r["recall"]), ("F1", r["f1"]), ("ROC-AUC", r["macro_auc"])]):
        col.metric(k, f"{v:.3f}")
    c = st.columns(3); c[0].metric("Log loss", f"{r['log_loss']:.3f}"); c[1].metric("Brier score", f"{r['brier']:.3f}"); c[2].metric("5-fold CV F1", f"{r['cv_mean']:.3f} +/- {r['cv_std']:.3f}")
    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(4.5, 3.6)); ax.imshow(r["cm"], cmap="Blues"); ax.grid(False)
        ax.set(xticks=range(3), yticks=range(3), xticklabels=E.CLASSES, yticklabels=E.CLASSES, xlabel="Predicted", ylabel="Actual", title="Confusion matrix")
        for i in range(3):
            for j in range(3): ax.text(j, i, r["cm"][i, j], ha="center", va="center", color="white" if r["cm"][i, j] > r["cm"].max() / 2 else "black")
        show(fig)
    with b:
        fig, ax = plt.subplots(figsize=(4.5, 3.6))
        for (cl, (fpr, tpr, a_)), col in zip(r["rocs"].items(), [GREEN, BLUE, ORANGE]): ax.plot(fpr, tpr, color=col, label=f"{cl} (AUC {a_:.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (one vs rest)"); ax.legend(fontsize=7); show(fig)
    st.subheader("Compare all algorithms")
    if st.button("Run all 7 algorithms"):
        rows = {n: {k: classifier(n)[k] for k in ["accuracy", "f1", "macro_auc", "log_loss"]} for n in E.CLASSIFIER_NAMES}
        t = pd.DataFrame(rows).T.sort_values("f1", ascending=False); st.dataframe(t.round(3))
        fig, ax = plt.subplots(figsize=(6, 3.2)); ax.barh(t.index, t.f1, color=BLUE); ax.invert_yaxis(); ax.set(title="Macro F1 on test set", xlim=(0, 1)); show(fig)
    st.subheader("Classify a house")
    row = house_inputs("cl"); label, p = E.predict_class(r, row)
    st.success(f"Predicted class: **{label}** ({name})")
    st.dataframe(pd.DataFrame({"probability": dict(zip(E.CLASSES, p))}).round(3))

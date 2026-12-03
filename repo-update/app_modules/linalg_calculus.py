"""Linear Algebra and Calculus."""
import numpy as np
import pandas as pd
import streamlit as st
from . import engine as E
from .common import data, show, plt, sns, BLUE, ORANGE, RED, GREY, GREEN


def render():
    df = data()
    st.header("Linear Algebra and Calculus")
    t1, t2, t3, t4 = st.tabs(["Vectors and matrices", "PCA and SVD", "Derivatives", "Gradient descent"])
    cols = E.NUMERIC

    with t1:
        st.write("Each house is a **vector** of numbers; the whole table is a **matrix** X (one row per house).")
        k = st.slider("Rows shown", 3, 10, 5)
        st.dataframe(df[cols].head(k), hide_index=True)
        a, b = st.columns(2)
        i = a.number_input("House A (row)", 0, len(df) - 1, 0); j = b.number_input("House B (row)", 0, len(df) - 1, 1)
        va, vb = df[cols].iloc[int(i)].to_numpy(float), df[cols].iloc[int(j)].to_numpy(float)
        st.write(f"Dot product A.B = **{va @ vb:,.1f}**;  length |A| = **{np.linalg.norm(va):,.1f}**;  "
                 f"cosine similarity = **{va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)):.4f}**")
        st.write("Cross product (first 3 features): ", np.cross(va[:3], vb[:3]).round(1).tolist())
        X, _ = E.design_matrix(df, cols); f = E.matrix_facts(X)
        det = f["det(X'X)"]
        st.write(f"Design matrix shape {f['shape']}, rank **{f['rank']}**, det(X'X) = **{det:.3e}**")
        st.write("Eigenvalues of X'X:", np.round(f["eigenvalues(X'X)"], 1).tolist())
        st.caption("Normal equation: w = (X'X)^-1 X'y. It works because det(X'X) is not zero (the columns are independent).")
        fig, ax = plt.subplots(figsize=(5, 4)); sns.heatmap(f["G"], cmap="Blues", ax=ax, cbar=False); ax.set(title="X'X matrix"); show(fig)

    with t2:
        p, Z = E.pca_fit(df, cols)
        ev = p.explained_variance_ratio_
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.2)); ax.bar(range(1, len(ev) + 1), ev, color=BLUE)
            ax.plot(range(1, len(ev) + 1), np.cumsum(ev), color=ORANGE, marker="o"); ax.set(title="PCA explained variance", xlabel="component"); show(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.2)); sc = ax.scatter(Z[:, 0], Z[:, 1], c=df.Price_Lakhs, cmap="viridis", s=10)
            plt.colorbar(sc, ax=ax, label="price"); ax.set(title="Houses on the first 2 components", xlabel="PC1", ylabel="PC2"); show(fig)
        st.write(f"The first two components keep **{ev[:2].sum():.1%}** of the information.")
        st.dataframe(pd.DataFrame(p.components_[:2], index=["PC1", "PC2"], columns=cols).round(3))
        sv = E.svd_values(df, cols); st.write("Singular values (SVD):", np.round(sv, 2).tolist())

    with t3:
        col = st.selectbox("Feature", cols, index=0)
        grid, J, slope, w_best = E.derivative_demo(df, col)
        w0 = st.slider("Weight w", float(grid.min()), float(grid.max()), 5.0)
        fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(grid, J, color=BLUE)
        m = slope(w0); y0 = np.interp(w0, grid, J)
        ax.plot(grid, y0 + m * (grid - w0), color=ORANGE, ls="--", label=f"tangent, slope = {m:.2f}")
        ax.scatter([w0], [y0], color=RED, zorder=3); ax.axvline(w_best, color=GREEN, ls=":", label=f"minimum at {w_best:.2f}")
        ax.set(ylim=(0, J.max()), title="Cost J(w) and its derivative", xlabel="w"); ax.legend(); show(fig)
        st.latex(r"J(w)=\frac{1}{2m}\sum (w x_i-y_i)^2 \quad \frac{dJ}{dw}=\frac{1}{m}\sum (w x_i-y_i)x_i")
        st.info("Slope negative: increase w.  Slope positive: decrease w.  Slope zero: you are at the minimum.")

    with t4:
        feats = st.multiselect("Features", cols, default=["Area_sqft", "Bedrooms", "Neighborhood_Rating"])
        if not feats: st.warning("Pick at least one feature."); return
        c = st.columns(2); alpha = c[0].select_slider("Learning rate", [0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 1.2], value=0.1)
        iters = c[1].slider("Iterations", 10, 3000, 500, 10)
        r = E.run_gd(df, feats, alpha, iters)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.2)); ax.plot(r["costs"], color=BLUE); ax.axhline(r["cost_exact"], color=RED, ls="--", label="exact minimum")
            ax.set(yscale="log", title="Cost during gradient descent", xlabel="iteration"); ax.legend(); show(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.2)); x = np.arange(len(r["w"]))
            ax.bar(x - .2, r["w"], .4, label="gradient descent", color=BLUE); ax.bar(x + .2, r["w_exact"], .4, label="normal equation", color=ORANGE)
            ax.set_xticks(x); ax.set_xticklabels(["b0"] + feats, rotation=30, ha="right", fontsize=7); ax.legend(); ax.set(title="Weights"); show(fig)
        c = st.columns(3); c[0].metric("Final cost", f"{r['costs'][-1]:.3f}"); c[1].metric("Exact cost", f"{r['cost_exact']:.3f}")
        c[2].metric("Largest weight gap", f"{r['max_gap']:.2e}")
        if not np.isfinite(r["costs"][-1]) or r["costs"][-1] > r["costs"][0]: st.error("The cost is growing: the learning rate is too large (steps overshoot).")
        elif r["max_gap"] > 0.01: st.warning("Not converged yet: try more iterations or a larger learning rate.")
        else: st.success("Converged to the normal-equation solution.")

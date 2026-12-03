"""Pure-Python computation layer of the app (no Streamlit here, so it can be unit-tested)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              RandomForestClassifier, GradientBoostingClassifier)
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_curve, auc, log_loss, brier_score_loss)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import NUMERIC, CATEGORICAL, TARGET, SEED, HIGH_PRICE          # noqa: E402
from utils import build_features, metrics                                    # noqa: E402
from correlation_regression import ols, vif                                  # noqa: E402
from numpy_math import cost, gradient_descent                                # noqa: E402

CLASSES = ["Budget", "Mid-range", "Premium"]
LOCATIONS = ["Rural", "Suburban", "Urban"]
FURNISHING = ["Unfurnished", "Semi-Furnished", "Furnished"]


# ---------------------------------------------------------------- data ---------------
def load_data(path=None):
    return pd.read_csv(path or ROOT / "data" / "house_prices_clean.csv")


def split(df):
    """Same random 70/15/15 split as the main pipeline."""
    idx = np.random.default_rng(SEED).permutation(len(df))
    a, b = int(.70 * len(df)), int(.85 * len(df))
    return df.iloc[idx[:a]], df.iloc[idx[a:b]], df.iloc[idx[b:]]


def house_row(area, bed, bath, age, dist, rate, park, loc, furn):
    return pd.DataFrame([{"Area_sqft": area, "Bedrooms": bed, "Bathrooms": bath, "Age_years": age,
                          "Distance_to_City_km": dist, "Neighborhood_Rating": rate, "Parking_Spaces": park,
                          "Location_Type": loc, "Furnishing": furn}])


# ------------------------------------------------------------ statistics -------------
def describe(s):
    s = pd.Series(s).dropna()
    q1, q2, q3 = s.quantile([.25, .5, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mode = s.round(0).mode()
    return {"count": len(s), "mean": s.mean(), "median": q2, "mode (rounded)": float(mode.iloc[0]),
            "min": s.min(), "max": s.max(), "range": s.max() - s.min(), "variance": s.var(),
            "std dev": s.std(), "Q1": q1, "Q3": q3, "IQR": iqr, "skewness": float(stats.skew(s)),
            "outliers (1.5 x IQR)": int(((s < lo) | (s > hi)).sum())}


def confidence_interval(s, level=0.95):
    s = np.asarray(s, float); n = len(s)
    se = s.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf((1 + level) / 2, n - 1) * se
    return s.mean() - h, s.mean() + h, se


def sample_means(pop, n, reps, seed=SEED):
    rng = np.random.default_rng(seed)
    pop = np.asarray(pop, float)
    return np.array([rng.choice(pop, n, replace=True).mean() for _ in range(reps)])


def sampling_compare(df, n, seed=SEED):
    """Simple random sample vs proportional stratified sample (by location): mean price."""
    rng = np.random.default_rng(seed)
    srs = df.sample(n, random_state=int(rng.integers(1e6)))
    strat = df.groupby("Location_Type", group_keys=False).apply(
        lambda g: g.sample(max(1, round(n * len(g) / len(df))), random_state=int(rng.integers(1e6))))
    return srs[TARGET].mean(), strat[TARGET].mean()


def hypothesis_test(df, test, a, b=None, col=TARGET):
    """Return (statistic, p-value, effect size or None, description)."""
    if test == "Welch t-test":
        x, y = df[df.Location_Type == a][col], df[df.Location_Type == b][col]
        t, p = stats.ttest_ind(x, y, equal_var=False)
        sp = np.sqrt((x.var() + y.var()) / 2)
        return t, p, (x.mean() - y.mean()) / sp, f"H0: mean {col} of {a} = mean {col} of {b}"
    if test == "Mann-Whitney U":
        x, y = df[df.Location_Type == a][col], df[df.Location_Type == b][col]
        u, p = stats.mannwhitneyu(x, y)
        return u, p, None, f"H0: {a} and {b} {col} distributions are the same"
    groups = [g[col].to_numpy() for _, g in df.groupby("Location_Type")]
    f, p = stats.f_oneway(*groups)
    return f, p, None, f"H0: mean {col} is equal in all three locations"


# ------------------------------------------------------------ probability ------------
def conditional_prob(df, cond_col, cond_val, thr=HIGH_PRICE):
    high = df[TARGET] > thr
    c = df[cond_col] == cond_val
    return {"P(High)": high.mean(), "P(Condition)": c.mean(), "P(High and Condition)": (high & c).mean(),
            "P(High | Condition)": (high & c).sum() / max(c.sum(), 1),
            "P(Condition | High)": (high & c).sum() / max(high.sum(), 1)}


def bayes(prior, sens, fpr):
    """P(H|E) = P(E|H)P(H) / [P(E|H)P(H) + P(E|~H)P(~H)]"""
    ev = sens * prior + fpr * (1 - prior)
    return sens * prior / ev if ev else float("nan")


def lln(p, n=3000, seed=SEED):
    flips = np.random.default_rng(seed).random(n) < p
    return np.cumsum(flips) / np.arange(1, n + 1)


# ------------------------------------------------- linear algebra / calculus ---------
def design_matrix(df, cols):
    X = df[cols].to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    return np.column_stack([np.ones(len(Z)), Z]), df[TARGET].to_numpy(float)


def matrix_facts(X):
    G = X.T @ X
    return {"shape": X.shape, "rank": int(np.linalg.matrix_rank(X)), "det(X'X)": float(np.linalg.det(G)),
            "eigenvalues(X'X)": np.sort(np.linalg.eigvalsh(G))[::-1], "G": G}


def pca_fit(df, cols, k=2):
    Z = StandardScaler().fit_transform(df[cols])
    p = PCA(n_components=min(len(cols), 7)).fit(Z)
    return p, p.transform(Z)[:, :k]


def svd_values(df, cols):
    Z = StandardScaler().fit_transform(df[cols])
    return np.linalg.svd(Z, compute_uv=False)


def run_gd(df, cols, alpha, iters):
    X, y = design_matrix(df, cols)
    w, costs, path = gradient_descent(X, y, alpha, iters)
    w_exact = np.linalg.solve(X.T @ X, X.T @ y)
    return {"w": w, "w_exact": w_exact, "costs": costs, "path": path, "cost_exact": cost(X, y, w_exact),
            "max_gap": float(np.max(np.abs(w - w_exact)))}


def derivative_demo(df, col, w1_grid=None):
    """One-feature cost curve J(w1) with the slope (derivative) at a chosen point."""
    x = df[col].to_numpy(float); y = df[TARGET].to_numpy(float)
    x = (x - x.mean()) / x.std(); y0 = y - y.mean()
    grid = np.linspace(-30, 60, 181) if w1_grid is None else w1_grid
    J = np.array([np.mean((w * x - y0) ** 2) / 2 for w in grid])
    slope = lambda w: float(np.mean((w * x - y0) * x))
    return grid, J, slope, float(np.sum(x * y0) / np.sum(x * x))


# ----------------------------------------------------- correlation / regression -------
def correlations(df):
    cols = NUMERIC + [TARGET]
    return df[cols].corr("pearson"), df[cols].corr("spearman")


def pair_stats(df, a, b):
    r, pr = stats.pearsonr(df[a], df[b]); rho, ps = stats.spearmanr(df[a], df[b])
    return {"covariance": float(np.cov(df[a], df[b])[0, 1]), "Pearson r": r, "Pearson p": pr,
            "Spearman rho": rho, "Spearman p": ps}


def simple_regression(df, col):
    x, y = df[col].to_numpy(float), df[TARGET].to_numpy(float)
    res = stats.linregress(x, y)
    return res, res.intercept + res.slope * x


def multiple_regression(df):
    X = build_features(df); y = df[TARGET].to_numpy(float)
    beta, table, r2, adj = ols(X.to_numpy(), y, list(X.columns))
    return table, r2, adj, vif(X), np.column_stack([np.ones(len(X)), X]) @ beta


# ------------------------------------------------------------- ML: regression -------
def train_regressors(df):
    tr, va, te = split(df)
    Xtr, Xva, Xte = build_features(tr), build_features(va), build_features(te)
    ytr = tr[TARGET].to_numpy()
    models = {"Multiple Linear Regression": LinearRegression().fit(Xtr, ytr),
              "Random Forest": RandomForestRegressor(300, max_depth=8, min_samples_leaf=3, random_state=SEED, n_jobs=-1).fit(Xtr, ytr),
              "Gradient Boosting": GradientBoostingRegressor(learning_rate=.1, n_estimators=300, max_depth=2, random_state=SEED).fit(Xtr, ytr)}
    table = pd.DataFrame({k: metrics(te[TARGET], m.predict(Xte)) for k, m in models.items()}).T
    return models, table, (te[TARGET].to_numpy(), {k: m.predict(Xte) for k, m in models.items()})


def predict_price(models, row):
    X = build_features(row)
    return {k: float(m.predict(X)[0]) for k, m in models.items()}


# ----------------------------------------------------------- ML: classification ------
def class_cutoffs(df):
    tr, _, _ = split(df)
    return np.percentile(tr[TARGET], [100 / 3, 200 / 3])


def classifier_zoo(name, p=None):
    p = p or {}
    s = lambda est: make_pipeline(StandardScaler(), est)
    return {"Logistic Regression": lambda: s(LogisticRegression(C=p.get("C", 1.0), max_iter=2000, random_state=SEED)),
            "K-Nearest Neighbours": lambda: s(KNeighborsClassifier(n_neighbors=p.get("k", 9))),
            "Naive Bayes": lambda: s(GaussianNB()),
            "Decision Tree": lambda: DecisionTreeClassifier(max_depth=p.get("depth", 5), min_samples_leaf=5, random_state=SEED),
            "SVM (RBF)": lambda: s(SVC(C=p.get("C", 10.0), probability=True, random_state=SEED)),
            "Random Forest": lambda: RandomForestClassifier(200, max_depth=p.get("depth", 8), random_state=SEED, n_jobs=-1),
            "Gradient Boosting": lambda: GradientBoostingClassifier(max_depth=2, n_estimators=150, random_state=SEED)}[name]()


CLASSIFIER_NAMES = ["Logistic Regression", "K-Nearest Neighbours", "Naive Bayes", "Decision Tree",
                    "SVM (RBF)", "Random Forest", "Gradient Boosting"]


def train_classifier(df, name, params=None):
    cuts = class_cutoffs(df)
    tr, va, te = split(df)
    Xtr, Xte = build_features(tr), build_features(te)
    ytr, yte = np.digitize(tr[TARGET], cuts), np.digitize(te[TARGET], cuts)
    model = classifier_zoo(name, params).fit(Xtr, ytr)
    yhat, proba = model.predict(Xte), model.predict_proba(Xte)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, yhat, average="macro", zero_division=0)
    onehot = np.eye(3)[yte]
    rocs = {}
    for k, c in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(onehot[:, k], proba[:, k]); rocs[c] = (fpr, tpr, auc(fpr, tpr))
    cv = cross_val_score(classifier_zoo(name, params), Xtr, ytr, cv=5, scoring="f1_macro")
    return {"model": model, "cuts": cuts, "accuracy": accuracy_score(yte, yhat), "precision": pr, "recall": rc, "f1": f1,
            "cm": confusion_matrix(yte, yhat), "rocs": rocs, "macro_auc": float(np.mean([v[2] for v in rocs.values()])),
            "log_loss": log_loss(yte, proba, labels=[0, 1, 2]),
            "brier": float(np.mean([brier_score_loss(onehot[:, k], proba[:, k]) for k in range(3)])),
            "cv_mean": cv.mean(), "cv_std": cv.std()}


def predict_class(result, row):
    p = result["model"].predict_proba(build_features(row))[0]
    return CLASSES[int(np.argmax(p))], p

"""H3: 지역 인종구성이 부도 예측에 더하는 정보.

모형 A는 심사 전 재무변수, B는 A에 인종구성, C는 B에 등급과 금리를 더한 것이다.
2013년까지의 대출로 학습하고 2014~2015년 대출로 평가한다.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import xgboost as xgb
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TRAIN_MAX_YEAR = 2013
TEST_MIN_YEAR, TEST_MAX_YEAR = 2014, 2015
SHAP_SAMPLE_N = 20_000

FIN_VARS_PREDECISION = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
    "amount",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "total_acc",
]
CAT_VARS_PREDECISION = ["home_ownership", "verification_status", "purpose", "application_type"]
GRADE_OUTPUT_VARS = ["grade", "int_rate"]
RACE_VARS = ["pct_white", "pct_black", "pct_asian", "pct_native", "pct_hispanic"]


def prep_features(df, num_vars, cat_vars):
    X = df[num_vars + cat_vars].copy()
    return X


def delong_auc_test(y_true, scores_a, scores_b):
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind="mergesort")
    y_true = y_true[order]
    scores_a = np.asarray(scores_a)[order]
    scores_b = np.asarray(scores_b)[order]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos

    def midrank(x):
        J = np.argsort(x)
        Z = x[J]
        n = len(x)
        T = np.zeros(n)
        i = 0
        while i < n:
            j = i
            while j < n and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        T2 = np.empty(n)
        T2[J] = T
        return T2

    def compute_midrank_pair(scores):
        pos = scores[:n_pos]
        neg = scores[n_pos:]
        tx = midrank(pos)
        ty = midrank(neg)
        tz = midrank(scores)
        auc = tz[:n_pos].sum() / n_pos / n_neg - (n_pos + 1) / (2 * n_neg)
        v01 = (tz[:n_pos] - tx) / n_neg
        v10 = 1 - (tz[n_pos:] - ty) / n_pos
        return auc, v01, v10

    aucs, v01s, v10s = [], [], []
    for s in (scores_a, scores_b):
        auc, v01, v10 = compute_midrank_pair(s)
        aucs.append(auc)
        v01s.append(v01)
        v10s.append(v10)

    v01 = np.vstack(v01s)
    v10 = np.vstack(v10s)
    sx = np.cov(v01) / n_pos
    sy = np.cov(v10) / n_neg
    cov = sx + sy
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else np.nan
    from scipy.stats import norm

    p = 2 * (1 - norm.cdf(abs(z)))
    return aucs[0], aucs[1], z, p


def fit_xgb(X_train, y_train, X_test):
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_STATE,
        eval_metric="auc",
    )
    model.fit(X_train, y_train)
    return model, model.predict_proba(X_test)[:, 1]


def main():
    df = pd.read_parquet(PROCESSED_DIR / "accepted_outcome.parquet")
    print(f"[load] accepted_outcome: {len(df):,} rows")

    df = df.copy()
    # 평가 기간에만 나오는 범주가 있어 나누기 전에 범주를 고정한다
    for c in CAT_VARS_PREDECISION + ["grade"]:
        df[c] = df[c].astype("category")

    train = df[df["app_year"] <= TRAIN_MAX_YEAR]
    test = df[(df["app_year"] >= TEST_MIN_YEAR) & (df["app_year"] <= TEST_MAX_YEAR)]

    y_train, y_test = train["default"].astype(int), test["default"].astype(int)

    # Model A: pre-decision financial vars only
    Xa_train = prep_features(train, FIN_VARS_PREDECISION, CAT_VARS_PREDECISION)
    Xa_test = prep_features(test, FIN_VARS_PREDECISION, CAT_VARS_PREDECISION)
    model_a, scores_a = fit_xgb(Xa_train, y_train, Xa_test)
    auc_a = roc_auc_score(y_test, scores_a)
    print(f"[Model A: pre-decision financial only] AUC = {auc_a:.4f}")

    # Model B: A + race
    Xb_train = pd.concat(
        [Xa_train, train[RACE_VARS].reset_index(drop=True).set_axis(Xa_train.index)], axis=1
    )
    Xb_test = pd.concat(
        [Xa_test, test[RACE_VARS].reset_index(drop=True).set_axis(Xa_test.index)], axis=1
    )
    model_b, scores_b = fit_xgb(Xb_train, y_train, Xb_test)
    auc_b = roc_auc_score(y_test, scores_b)
    print(
        f"[Model B: A + zip3 race composition] AUC = {auc_b:.4f} (delta vs A={auc_b - auc_a:+.4f})"
    )

    # Model C: B + grade and int_rate
    Xc_train = Xb_train.copy()
    Xc_test = Xb_test.copy()
    for c in GRADE_OUTPUT_VARS:
        if c == "grade":
            Xc_train[c] = (
                train["grade"].reset_index(drop=True).set_axis(Xc_train.index).astype("category")
            )
            Xc_test[c] = (
                test["grade"].reset_index(drop=True).set_axis(Xc_test.index).astype("category")
            )
        else:
            Xc_train[c] = train[c].reset_index(drop=True).set_axis(Xc_train.index)
            Xc_test[c] = test[c].reset_index(drop=True).set_axis(Xc_test.index)
    model_c, scores_c = fit_xgb(Xc_train, y_train, Xc_test)
    auc_c = roc_auc_score(y_test, scores_c)
    print(f"[Model C: B + grade/int_rate] AUC = {auc_c:.4f} (delta vs B={auc_c - auc_b:+.4f})")

    auc_ab_a, auc_ab_b, z_ab, p_ab = delong_auc_test(y_test.values, scores_a, scores_b)
    auc_bc_a, auc_bc_b, z_bc, p_bc = delong_auc_test(y_test.values, scores_b, scores_c)
    print(f"[DeLong A vs B] z={z_ab:.3f} p={p_ab:.4g}")
    print(f"[DeLong B vs C] z={z_bc:.3f} p={p_bc:.4g}")

    pd.DataFrame(
        [
            {
                "model": "A: pre-decision financial only",
                "auc": auc_a,
                "delta_vs_prev": np.nan,
                "delong_z_vs_prev": np.nan,
                "delong_p_vs_prev": np.nan,
                "n_train": len(train),
                "n_test": len(test),
            },
            {
                "model": "B: A + zip3 race composition",
                "auc": auc_b,
                "delta_vs_prev": auc_b - auc_a,
                "delong_z_vs_prev": z_ab,
                "delong_p_vs_prev": p_ab,
                "n_train": len(train),
                "n_test": len(test),
            },
            {
                "model": "C: B + grade/int_rate (LendingClub output)",
                "auc": auc_c,
                "delta_vs_prev": auc_c - auc_b,
                "delong_z_vs_prev": z_bc,
                "delong_p_vs_prev": p_bc,
                "n_train": len(train),
                "n_test": len(test),
            },
        ]
    ).to_csv(TABLES_DIR / "stage3_model_ABC_auc_comparison.csv", index=False)

    # SHAP on Model C (full model)
    shap_sample = Xc_test.sample(n=min(SHAP_SAMPLE_N, len(Xc_test)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(model_c)
    shap_values = explainer.shap_values(shap_sample)

    plt.figure()
    shap.summary_plot(shap_values, shap_sample, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage3_shap_summary.png", dpi=300)
    plt.close()

    mean_abs_shap = pd.Series(
        np.abs(shap_values).mean(axis=0), index=shap_sample.columns
    ).sort_values(ascending=False)
    mean_abs_shap.to_csv(TABLES_DIR / "stage3_shap_feature_importance.csv")

    # correlation heatmap: financial features vs race vars (pairwise, for reference)
    numeric_fin = train[FIN_VARS_PREDECISION + RACE_VARS].select_dtypes(include=[np.number])
    corr = numeric_fin.corr().loc[FIN_VARS_PREDECISION, RACE_VARS]
    plt.figure(figsize=(6, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.5)
    plt.title("Financial feature vs. zip3 race-share correlation (pairwise)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage3_feature_race_corr_heatmap.png", dpi=300)
    plt.close()
    corr.to_csv(TABLES_DIR / "stage3_feature_race_correlation.csv")

    fin_numeric = [c for c in FIN_VARS_PREDECISION]
    prox_df = train[fin_numeric + ["pct_nonwhite"]].dropna()
    Xp = StandardScaler().fit_transform(prox_df[fin_numeric])
    yp = prox_df["pct_nonwhite"].values
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 25), cv=5)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pred_cv = cross_val_predict(ridge, Xp, yp, cv=kf)
    r2_cv = r2_score(yp, pred_cv)
    ridge.fit(Xp, yp)
    coefs = pd.Series(ridge.coef_, index=fin_numeric).sort_values(key=abs, ascending=False)
    print(f"  cross-validated R2 (pct_nonwhite ~ all financial vars, Ridge) = {r2_cv:.4f}")
    print(coefs.to_string())
    pd.DataFrame({"cv_r2": [r2_cv]}).to_csv(
        TABLES_DIR / "stage3_proxy_capacity_r2.csv", index=False
    )
    coefs.to_csv(TABLES_DIR / "stage3_proxy_capacity_ridge_coefs.csv")


if __name__ == "__main__":
    main()

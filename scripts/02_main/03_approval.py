"""H1: 지역 인종구성과 승인 확률.

재직 연수는 거절 신청의 90.6%가 0으로 기록되어 있어 통제변수에서 뺐다.
"""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N_LOGIT = 800_000
SUBSAMPLE_N_TREE = 2_000_000

FIN_VARS = ["amount", "credit_score_proxy", "dti"]
RACE_SIMPLE = ["pct_nonwhite"]
RACE_DETAIL = ["pct_black", "pct_asian", "pct_native", "pct_hispanic"]


def build_design(df, race_vars):
    X = df[FIN_VARS + race_vars].copy()
    year_dummies = pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True)
    state_dummies = pd.get_dummies(df["state"], prefix="state", drop_first=True)
    X = pd.concat([X, year_dummies, state_dummies], axis=1)
    X = sm.add_constant(X, has_constant="add")
    return X.astype(float)


def fit_logit(df, race_vars, label):
    X = build_design(df, race_vars)
    y = df["approved"].astype(float)
    model = sm.GLM(y, X, family=sm.families.Binomial())
    result = model.fit(cov_type="cluster", cov_kwds={"groups": df["state"].values})

    out = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    )
    out = out.loc[FIN_VARS + race_vars + ["const"]]
    out.to_csv(TABLES_DIR / f"stage1_{label}_coefs.csv")

    with open(TABLES_DIR / f"stage1_{label}_summary.txt", "w") as f:
        f.write(str(result.summary()))

    print(f"\n[{label}] n={len(df):,}  pseudo-R2={1 - result.llf / result.llnull:.4f}")
    print(out.to_string())
    return result, out


def fit_tree_comparison(df):
    y = df["approved"].astype(int)
    X_fin = df[FIN_VARS].copy()
    X_full = df[FIN_VARS + RACE_SIMPLE].copy()

    results = {}
    for name, X in [("financial_only", X_fin), ("financial_plus_race", X_full)]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE
        )
        clf.fit(X_tr, y_tr)
        pred = clf.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, pred)
        results[name] = auc
        print(f"  [tree] {name}: AUC={auc:.4f} (n_train={len(X_tr):,}, n_test={len(X_te):,})")

    pd.Series(results, name="auc").to_csv(TABLES_DIR / "stage1_tree_auc_comparison.csv")
    return results


def main():
    df = pd.read_parquet(PROCESSED_DIR / "approval_combined.parquet")
    print(f"[load] approval_combined: {len(df):,} rows, approved rate={df['approved'].mean():.1%}")

    required = FIN_VARS + RACE_DETAIL + ["pct_nonwhite", "state", "app_year"]
    before = len(df)
    df = df.dropna(subset=required)
    print(
        f"[dropna] required regression vars: {before:,} -> {len(df):,} rows "
        f"({before - len(df):,} dropped)"
    )

    logit_df = df.sample(n=min(SUBSAMPLE_N_LOGIT, len(df)), random_state=RANDOM_STATE)
    print(
        f"[subsample] logit sample n={len(logit_df):,} (of {len(df):,}), random_state={RANDOM_STATE}"
    )

    fit_logit(logit_df, RACE_SIMPLE, "rq1_simple")
    fit_logit(logit_df, RACE_DETAIL, "rq1_detail")

    tree_df = df.sample(n=min(SUBSAMPLE_N_TREE, len(df)), random_state=RANDOM_STATE)
    print(f"\n[subsample] tree sample n={len(tree_df):,} (of {len(df):,})")
    fit_tree_comparison(tree_df)


if __name__ == "__main__":
    main()

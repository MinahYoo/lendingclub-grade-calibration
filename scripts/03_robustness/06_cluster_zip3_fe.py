"""zip3 군집 표준오차와 zip3 고정효과."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 1_000_000
SUBSAMPLE_N_ZIP3FE = 300_000
FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]


def build_design(df, use_zip3_fe=False):
    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    parts = [
        X,
        pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
        pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
    ]
    if use_zip3_fe:
        parts.append(pd.get_dummies(df["zip3"], prefix="zip3", drop_first=True))
    else:
        parts.append(pd.get_dummies(df["state"], prefix="state", drop_first=True))
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df, cluster_col, use_zip3_fe=False):
    X = build_design(df, use_zip3_fe)
    y = df["default"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df[cluster_col].values}
    )
    return (
        result.params["pct_nonwhite"],
        result.bse["pct_nonwhite"],
        result.pvalues["pct_nonwhite"],
    )


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "zip3", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "zip3", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] {before:,} -> {len(df):,} rows")
    n_zip3 = df["zip3"].nunique()
    n_state = df["state"].nunique()
    print(f"[clusters] {n_zip3:,} unique zip3 clusters vs {n_state} state clusters")

    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
        print(f"[subsample] n={len(df):,}")

    print("\n--- clustering comparison (state FE + year FE, sub_grade FE) ---")
    rows = []
    for cluster_col in ["state", "zip3"]:
        coef, se, p = fit(df, cluster_col, use_zip3_fe=False)
        rows.append(
            {
                "cluster": cluster_col,
                "n_clusters": df[cluster_col].nunique(),
                "coef_pct_nonwhite": coef,
                "std_err": se,
                "p_value": p,
            }
        )
        print(
            f"  [cluster={cluster_col}] n_clusters={df[cluster_col].nunique()} "
            f"coef={coef:.4f} se={se:.4f} p={p:.4g}"
        )
    pd.DataFrame(rows).to_csv(OUT / "rq2_clustering_comparison.csv", index=False)

    print("\n--- zip3 FE instead of state FE (within-zip3 identification) ---")
    coef, se, p = fit(df, "zip3", use_zip3_fe=True)
    print(f"  [zip3 FE, zip3-clustered SE] coef={coef:.4f} se={se:.4f} p={p:.4g}")
    pd.DataFrame(
        [
            {
                "spec": "zip3 FE + year FE (within-zip3), zip3-clustered SE",
                "n": len(df),
                "coef_pct_nonwhite": coef,
                "std_err": se,
                "p_value": p,
            }
        ]
    ).to_csv(OUT / "rq2_zip3_fe_robustness.csv", index=False)


if __name__ == "__main__":
    main()

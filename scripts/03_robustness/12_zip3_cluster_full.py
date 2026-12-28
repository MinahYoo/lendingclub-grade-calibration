"""전체 표본의 zip3 군집 표준오차."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]


def main():
    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "zip3", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "zip3", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] {before:,} -> {len(df):,} rows")
    print(f"[clusters] state={df['state'].nunique()}, zip3={df['zip3'].nunique()}")

    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    X = pd.concat(
        [
            X,
            pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
            pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
            pd.get_dummies(df["state"], prefix="state", drop_first=True),
        ],
        axis=1,
    )
    X = sm.add_constant(X, has_constant="add").astype(float)
    y = df["default"].astype(float)

    print(f"[fit] n={len(df):,}, k={X.shape[1]} columns")
    rows = []
    for cluster_col in ["state", "zip3"]:
        result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": df[cluster_col].values}
        )
        coef = result.params["pct_nonwhite"]
        se = result.bse["pct_nonwhite"]
        p = result.pvalues["pct_nonwhite"]
        rows.append(
            {
                "cluster": cluster_col,
                "n_clusters": df[cluster_col].nunique(),
                "n": len(df),
                "coef_pct_nonwhite": coef,
                "std_err": se,
                "p_value": p,
            }
        )
        print(
            f"  [cluster={cluster_col}, n_clusters={df[cluster_col].nunique()}] "
            f"coef={coef:.4f} se={se:.4f} p={p:.4g}"
        )

    pd.DataFrame(rows).to_csv(OUT / "rq2_full_sample_zip3_cluster.csv", index=False)


if __name__ == "__main__":
    main()

"""표본기간을 바꾼 H2 계수."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 1_000_000
FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]


def build_design(df):
    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    parts = [
        X,
        pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
        pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
        pd.get_dummies(df["state"], prefix="state", drop_first=True),
    ]
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df):
    X = build_design(df)
    y = df["default"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    return (
        result.params["pct_nonwhite"],
        result.bse["pct_nonwhite"],
        result.pvalues["pct_nonwhite"],
    )


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] {before:,} -> {len(df):,} rows")

    periods = {
        "full period (2007-2018)": df,
        "2012+ (removes pre-2012 ACS approximation)": df[df["app_year"] >= 2012],
        "2012-2015 (removes approximation AND censoring)": df[
            (df["app_year"] >= 2012) & (df["app_year"] <= 2015)
        ],
    }

    rows = []
    for label, g in periods.items():
        g_fit = g
        if len(g_fit) > SUBSAMPLE_N:
            g_fit = g_fit.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
        coef, se, p = fit(g_fit)
        rows.append(
            {
                "period": label,
                "n": len(g_fit),
                "coef_pct_nonwhite": coef,
                "std_err": se,
                "p_value": p,
            }
        )
        print(f"  [{label}] n={len(g_fit):,} coef={coef:.4f} se={se:.4f} p={p:.4g}")

    pd.DataFrame(rows).to_csv(OUT / "rq2_clean_sample_periods.csv", index=False)


if __name__ == "__main__":
    main()

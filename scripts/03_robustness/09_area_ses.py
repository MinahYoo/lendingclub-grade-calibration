"""지역 소득, 빈곤, 실업, 학력, 자가보유율을 통제한 H2 계수."""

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
SES_VARS = [
    "median_hh_income",
    "poverty_rate",
    "unemployment_rate",
    "edu_bachelors_plus",
    "homeownership_rate",
]


def build_design(df, include_ses):
    cols = FIN_VARS + ["pct_nonwhite"] + (SES_VARS if include_ses else [])
    X = df[cols].copy()
    parts = [
        X,
        pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
        pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
        pd.get_dummies(df["state"], prefix="state", drop_first=True),
    ]
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df, include_ses):
    X = build_design(df, include_ses)
    y = df["default"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    return result


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "pct_nonwhite"] + FIN_VARS + SES_VARS,
    )
    required = FIN_VARS + SES_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna, incl. SES vars] {before:,} -> {len(df):,} rows")
    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
    print(f"[sample] n={len(df):,}")

    print("\n--- without SES controls ---")
    res_no_ses = fit(df, include_ses=False)
    coef0, se0, p0 = (
        res_no_ses.params["pct_nonwhite"],
        res_no_ses.bse["pct_nonwhite"],
        res_no_ses.pvalues["pct_nonwhite"],
    )
    print(f"  pct_nonwhite coef={coef0:.4f} se={se0:.4f} p={p0:.4g}")

    print(
        "\n--- with SES controls (median income, poverty, unemployment, education, homeownership) ---"
    )
    res_ses = fit(df, include_ses=True)
    coef1, se1, p1 = (
        res_ses.params["pct_nonwhite"],
        res_ses.bse["pct_nonwhite"],
        res_ses.pvalues["pct_nonwhite"],
    )
    print(f"  pct_nonwhite coef={coef1:.4f} se={se1:.4f} p={p1:.4g}")
    print("  SES variable coefficients:")
    for v in SES_VARS:
        print(f"    {v}: coef={res_ses.params[v]:.6f} p={res_ses.pvalues[v]:.4g}")

    out = pd.DataFrame(
        [
            {
                "spec": "without SES controls",
                "n": len(df),
                "coef_pct_nonwhite": coef0,
                "std_err": se0,
                "p_value": p0,
            },
            {
                "spec": "with area SES controls",
                "n": len(df),
                "coef_pct_nonwhite": coef1,
                "std_err": se1,
                "p_value": p1,
            },
        ]
        + [
            {
                "spec": f"SES coef: {v}",
                "n": len(df),
                "coef_pct_nonwhite": res_ses.params[v],
                "std_err": res_ses.bse[v],
                "p_value": res_ses.pvalues[v],
            }
            for v in SES_VARS
        ]
    )
    out.to_csv(OUT / "rq2_ses_controls_comparison.csv", index=False)


if __name__ == "__main__":
    main()

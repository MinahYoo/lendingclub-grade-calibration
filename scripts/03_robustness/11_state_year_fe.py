"""같은 30만 건에서 주·연도 고정효과와 주×연도 고정효과를 비교한다."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 300_000
FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]


def build_design(df, interact_state_year):
    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    parts = [X, pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True)]
    if interact_state_year:
        cell = df["state"].astype(str) + "_" + df["app_year"].astype(int).astype(str)
        parts.append(pd.get_dummies(cell, prefix="state_year", drop_first=True))
    else:
        parts.append(pd.get_dummies(df["state"], prefix="state", drop_first=True))
        parts.append(pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True))
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df, interact_state_year):
    X = build_design(df, interact_state_year)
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

    df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
    print(f"[subsample] n={len(df):,} (seed={RANDOM_STATE})")

    n_cells = (df["state"].astype(str) + "_" + df["app_year"].astype(int).astype(str)).nunique()
    print(f"[state x year cells] {n_cells}")

    rows = []
    for label, interact in [
        ("additive: state FE + year FE + sub_grade FE", False),
        ("interaction: state x year FE + sub_grade FE", True),
    ]:
        coef, se, p = fit(df, interact)
        rows.append(
            {"spec": label, "n": len(df), "coef_pct_nonwhite": coef, "std_err": se, "p_value": p}
        )
        print(f"  [{label}] coef={coef:.4f} se={se:.4f} p={p:.4g}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "state_year_fe_same_sample.csv", index=False)


if __name__ == "__main__":
    main()

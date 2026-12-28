"""H4: 지역 인종구성과 금리. 세부등급을 통제하기 전과 후를 비교한다."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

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
RACE_SIMPLE = ["pct_nonwhite"]
RACE_DETAIL = ["pct_black", "pct_asian", "pct_native", "pct_hispanic"]


def build_design(df, race_vars, with_subgrade_fe):
    X = df[FIN_VARS + race_vars].copy()
    parts = [X]
    if with_subgrade_fe:
        parts.append(pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True))
    parts.append(pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True))
    parts.append(pd.get_dummies(df["state"], prefix="state", drop_first=True))
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit_price_model(df, race_vars, with_subgrade_fe, label):
    X = build_design(df, race_vars, with_subgrade_fe)
    y = df["int_rate"].astype(float)
    result = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["state"].values})

    out = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "t": result.tvalues,
            "p_value": result.pvalues,
        }
    ).loc[FIN_VARS + race_vars + ["const"]]
    out.to_csv(TABLES_DIR / f"{label}_coefs.csv")

    print(
        f"\n[{label}] n={len(df):,} R2={result.rsquared:.4f} "
        f"(subgrade FE={'yes' if with_subgrade_fe else 'no'})"
    )
    print(out.to_string())
    return result, out


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_priced.parquet",
        columns=["int_rate", "sub_grade", "app_year", "state"]
        + FIN_VARS
        + RACE_DETAIL
        + ["pct_nonwhite"],
    )
    print(f"[load] accepted_priced (ALL accepted loans, any status): {len(df):,} rows")
    required = (
        FIN_VARS + RACE_DETAIL + ["pct_nonwhite", "state", "app_year", "sub_grade", "int_rate"]
    )
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] required regression vars: {before:,} -> {len(df):,} rows")

    cell_std = (
        df.groupby(["sub_grade", "app_year"])["int_rate"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    cell_std = cell_std[cell_std["count"] >= 200]
    cell_std.to_csv(TABLES_DIR / "stage4_within_subgrade_year_int_rate_variation.csv", index=False)
    print(
        f"\n[pre-check] mean within-(sub_grade,year)-cell int_rate std = "
        f"{cell_std['std'].mean():.4f} pp (n_cells={len(cell_std)}) "
        f"-- nonzero, so a residual pricing test is meaningful"
    )

    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
        print(f"[subsample] capped to {len(df):,} rows, random_state={RANDOM_STATE}")

    fit_price_model(df, RACE_SIMPLE, with_subgrade_fe=False, label="stage4_rq4_price_raw_simple")
    fit_price_model(df, RACE_DETAIL, with_subgrade_fe=False, label="stage4_rq4_price_raw_detail")
    fit_price_model(
        df, RACE_SIMPLE, with_subgrade_fe=True, label="stage4_rq4_price_residual_simple"
    )
    fit_price_model(
        df, RACE_DETAIL, with_subgrade_fe=True, label="stage4_rq4_price_residual_detail"
    )


if __name__ == "__main__":
    main()

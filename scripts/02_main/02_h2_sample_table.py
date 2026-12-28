"""H2 회귀표본의 기초통계 (논문 표 2)."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_N = 1_265_210

FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]
RACE_DETAIL = ["pct_black", "pct_asian", "pct_native", "pct_hispanic"]
RACE_SIMPLE = ["pct_nonwhite"]

SES_VARS = [
    "median_hh_income",
    "poverty_rate",
    "unemployment_rate",
    "edu_bachelors_plus",
    "homeownership_rate",
]

TABLE_VARS = (
    ["default"]
    + FIN_VARS[:1]  # credit_score_proxy
    + ["dti", "annual_inc", "revol_util", "term_months", "emp_length_years"]
    + ["int_rate"]
    + RACE_SIMPLE
    + SES_VARS
)

UNIT_NOTES = {
    "default": "0/1, 1=Charged Off (raw column: loan_status recoded)",
    "credit_score_proxy": "FICO points, ~300-850 scale (raw: (fico_range_low+fico_range_high)/2)",
    "dti": "percentage points, i.e. 18.5 means 18.5% (raw column: dti, LendingClub native scale)",
    "annual_inc": "US dollars/year (raw column: annual_inc)",
    "revol_util": "percentage points, i.e. 52.1 means 52.1% (raw column: revol_util); "
    "contains known raw-data outliers >100",
    "term_months": "months, effectively discrete {36, 60} (raw column: term, regex-parsed)",
    "emp_length_years": "years, {0,...,10}, 10 = '10+ years' top-coded, 0 = '<1 year' "
    "(raw column: emp_length, parsed)",
    "int_rate": "percentage points, i.e. 13.99 means 13.99% (raw column: int_rate). "
    "NOT a regressor in the H2 model itself -- reported for descriptive context only.",
    "pct_nonwhite": "share in [0,1] (zip3 x vintage, ACS5 B03002, population-weighted)",
    "median_hh_income": "US dollars (zip3 x vintage, ACS5 B19013, population-weighted; "
    "Census '-666666666 not computed' sentinel treated as missing)",
    "poverty_rate": "share in [0,1] (zip3 x vintage, ACS5 B17001)",
    "unemployment_rate": "share in [0,1] (zip3 x vintage, ACS5 B23025)",
    "edu_bachelors_plus": "share in [0,1], population 25+ (zip3 x vintage, ACS5 B15003)",
    "homeownership_rate": "share in [0,1] (zip3 x vintage, ACS5 B25003)",
}


def build_h2_sample():
    df = pd.read_parquet(PROCESSED_DIR / "accepted_outcome.parquet")
    n_raw = len(df)
    required = FIN_VARS + RACE_DETAIL + ["pct_nonwhite", "state", "app_year", "grade", "sub_grade"]
    df = df.dropna(subset=required)
    print(
        f"[sample] accepted_outcome.parquet: {n_raw:,} rows -> after dropna on "
        f"{required}: {len(df):,} rows"
    )
    if len(df) != EXPECTED_N:
        print(
            f"[WARN] n={len(df):,} does NOT match paper's reported n={EXPECTED_N:,} "
            f"-- diff={len(df) - EXPECTED_N:,}"
        )
    else:
        print(f"[OK] n={len(df):,} matches paper's reported Main H2 n={EXPECTED_N:,} exactly.")
    return df


def describe_row(s):
    s = s.dropna()
    return {
        "N": int(s.count()),
        "Mean": s.mean(),
        "SD": s.std(),
        "Min": s.min(),
        "Median": s.median(),
        "Max": s.max(),
    }


def main():
    df = build_h2_sample()

    rows = []
    for v in TABLE_VARS:
        r = describe_row(df[v])
        r["Variable"] = v
        r["Unit / Note"] = UNIT_NOTES[v]
        rows.append(r)

    out = pd.DataFrame(rows)[["Variable", "N", "Mean", "SD", "Min", "Median", "Max", "Unit / Note"]]
    out_path = TABLES_DIR / "descriptive_statistics.csv"
    out.to_csv(out_path, index=False)

    pd.set_option("display.width", 160)
    print(out.to_string(index=False))
    print(f"\n[ok] saved -> {out_path}")

    n_default1 = int(df["default"].sum())
    print(
        f"\n[default] N=1 (Charged Off) count = {n_default1:,} "
        f"({n_default1 / len(df):.4%} of n={len(df):,})"
    )

    print("\n[term_months] value counts:")
    print(df["term_months"].value_counts().sort_index().to_string())

    print(f"1. n == 1,265,210 : {'PASS' if len(df) == EXPECTED_N else 'FAIL'} (n={len(df):,})")

    pnw = df["pct_nonwhite"]
    print(
        f"2. pct_nonwhite range in [0,1]: min={pnw.min():.6f} max={pnw.max():.6f} -> "
        f"{'PASS' if pnw.min() >= 0 and pnw.max() <= 1 else 'FAIL'}"
    )

    q = pd.qcut(pnw, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
    print("3. pct_nonwhite quintile means (paper claims ~0.12/0.26/0.38/0.53/0.72):")
    print(pnw.groupby(q, observed=True).mean().to_string())

    sg = sorted(df["sub_grade"].dropna().unique().tolist())
    print(f"4. sub_grade unique values ({len(sg)}): {sg}")

    print("5. outlier / implausible-value checks:")
    print(f"   annual_inc <= 0 : {(df['annual_inc'] <= 0).sum():,}")
    print(f"   dti < 0         : {(df['dti'] < 0).sum():,}   dti > 60 : {(df['dti'] > 60).sum():,}")
    print(
        f"   revol_util > 100: {(df['revol_util'] > 100).sum():,} "
        f"(max={df['revol_util'].max():.1f}) -- known raw LendingClub data artifact, "
        f"NOT clipped/winsorized in 05_stage2_outcome_test.py, so left as-is here too"
    )
    print(
        f"   credit_score_proxy < 300 or > 850: "
        f"{((df['credit_score_proxy'] < 300) | (df['credit_score_proxy'] > 850)).sum():,}"
    )

    print(
        "6. winsorization/clipping/log-transform check: 05_stage2_outcome_test.py applies "
        "none of these to any FIN_VARS/RACE_VARS/SES_VARS before fitting (build_design() "
        "just concatenates raw columns + dummies) -- so no such transform needs to be "
        "replicated here for consistency."
    )


if __name__ == "__main__":
    main()

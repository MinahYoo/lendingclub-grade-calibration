"""2014년 10월 금리표 변경 전후의 H2 계수."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)

ANCHOR_DATE = pd.Timestamp("2014-10-29")  # most concretely documented single 8-K date
WINDOW_MONTHS = 6

FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]


def build_dataset():
    race_panel = pd.read_parquet(PROCESSED_DIR / "zip3_race_panel.parquet")
    race_panel["zip3"] = race_panel["zip3"].astype(str).str.zfill(3)

    cols = [
        "loan_amnt",
        "term",
        "int_rate",
        "grade",
        "sub_grade",
        "emp_length",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "issue_d",
        "loan_status",
        "purpose",
        "addr_state",
        "dti",
        "delinq_2yrs",
        "fico_range_low",
        "fico_range_high",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_util",
        "total_acc",
        "application_type",
        "zip3",
        "issue_year",
    ]
    df = pd.read_parquet(PROCESSED_DIR / "accepted_raw.parquet", columns=cols)
    df = df.rename(columns={"addr_state": "state"})
    df["default"] = df["loan_status"].map({"Fully Paid": 0, "Charged Off": 1})
    df = df.dropna(subset=["default", "issue_d"])
    df["credit_score_proxy"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)").astype(float)
    df["emp_length_years"] = df["emp_length"].astype(str).str.extract(r"(\d+)").astype(float)

    df["vintage"] = df["issue_year"].clip(lower=2012, upper=2018)
    df = df.merge(
        race_panel[["zip3", "vintage", "pct_nonwhite"]], on=["zip3", "vintage"], how="left"
    )
    return df


def fit(df, race_vars=("pct_nonwhite",), grade_col="sub_grade"):
    X = df[FIN_VARS + list(race_vars)].copy()
    grade_dummies = pd.get_dummies(df[grade_col], prefix=grade_col, drop_first=True)
    state_dummies = pd.get_dummies(df["state"], prefix="state", drop_first=True)
    X = pd.concat([X, grade_dummies, state_dummies], axis=1)
    X = sm.add_constant(X, has_constant="add").astype(float)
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

    df = build_dataset()
    required = FIN_VARS + ["pct_nonwhite", "state", "sub_grade", "default", "issue_d"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] {before:,} -> {len(df):,} rows")

    lo = ANCHOR_DATE - pd.DateOffset(months=WINDOW_MONTHS)
    hi = ANCHOR_DATE + pd.DateOffset(months=WINDOW_MONTHS)
    before_win = df[(df["issue_d"] >= lo) & (df["issue_d"] < ANCHOR_DATE)]
    after_win = df[(df["issue_d"] >= ANCHOR_DATE) & (df["issue_d"] < hi)]
    print(
        f"[windows] before: {lo.date()}..{ANCHOR_DATE.date()}, n={len(before_win):,} "
        f"(resolved: {before_win['default'].notna().sum():,}, "
        f"default_rate={before_win['default'].mean():.1%})"
    )
    print(
        f"[windows] after:  {ANCHOR_DATE.date()}..{hi.date()}, n={len(after_win):,} "
        f"(resolved: {after_win['default'].notna().sum():,}, "
        f"default_rate={after_win['default'].mean():.1%})"
    )

    rows = []
    for label, g in [
        (f"before ({lo.date()} to {ANCHOR_DATE.date()})", before_win),
        (f"after ({ANCHOR_DATE.date()} to {hi.date()})", after_win),
    ]:
        if len(g) < 5000 or g["default"].nunique() < 2:
            print(f"  [skip] {label}: n={len(g):,} too small or degenerate")
            continue
        coef, se, p = fit(g)
        rows.append(
            {"window": label, "n": len(g), "coef_pct_nonwhite": coef, "se": se, "p_value": p}
        )
        print(f"  [{label}] n={len(g):,} coef={coef:.4f} se={se:.4f} p={p:.4g}")

    full_2014 = df[df["issue_year"] == 2014]
    if len(full_2014) >= 5000:
        coef, se, p = fit(full_2014)
        rows.append(
            {
                "window": "full calendar year 2014",
                "n": len(full_2014),
                "coef_pct_nonwhite": coef,
                "se": se,
                "p_value": p,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tables" / "narrow_window_regression.csv", index=False)


if __name__ == "__main__":
    main()

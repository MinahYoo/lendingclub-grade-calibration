"""2015년 전후의 H2 계수."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BREAK_YEAR = 2015  # post starts here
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


def build_design(df, race_vars, grade_col="sub_grade"):
    X = df[FIN_VARS + race_vars].copy()
    grade_dummies = pd.get_dummies(df[grade_col], prefix=grade_col, drop_first=True)
    year_dummies = pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True)
    state_dummies = pd.get_dummies(df["state"], prefix="state", drop_first=True)
    X = pd.concat([X, grade_dummies, year_dummies, state_dummies], axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df, race_vars, grade_col="sub_grade"):
    X = build_design(df, race_vars, grade_col)
    y = df["default"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    out = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    ).loc[FIN_VARS + race_vars + ["const"]]
    return result, out


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "grade", "sub_grade", "app_year", "state"]
        + FIN_VARS
        + RACE_DETAIL
        + ["pct_nonwhite"],
    )
    required = (
        FIN_VARS
        + RACE_DETAIL
        + ["pct_nonwhite", "state", "app_year", "grade", "sub_grade", "default"]
    )
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] {before:,} -> {len(df):,} rows")

    eras = {
        "pre (app_year<=2014)": df[df["app_year"] <= BREAK_YEAR - 1],
        "post (app_year>=2015)": df[df["app_year"] >= BREAK_YEAR],
    }

    simple_rows, detail_rows = [], []
    for era_label, g in eras.items():
        print(f"\n--- {era_label}: n={len(g):,}, default_rate={g['default'].mean():.1%} ---")

        _, out_simple = fit(g, RACE_SIMPLE)
        coef, se, p = (
            out_simple.loc["pct_nonwhite", "coef"],
            out_simple.loc["pct_nonwhite", "std_err"],
            out_simple.loc["pct_nonwhite", "p_value"],
        )
        simple_rows.append(
            {"era": era_label, "n": len(g), "coef_pct_nonwhite": coef, "std_err": se, "p_value": p}
        )
        print(f"  [simple] pct_nonwhite coef={coef:.4f} se={se:.4f} p={p:.4g}")

        _, out_detail = fit(g, RACE_DETAIL)
        for var in RACE_DETAIL:
            detail_rows.append(
                {
                    "era": era_label,
                    "n": len(g),
                    "var": var,
                    "coef": out_detail.loc[var, "coef"],
                    "std_err": out_detail.loc[var, "std_err"],
                    "p_value": out_detail.loc[var, "p_value"],
                }
            )
        print("  [detail]")
        print(out_detail.loc[RACE_DETAIL].to_string())

    pd.DataFrame(simple_rows).to_csv(OUT / "rq2_era_split_simple_coefs.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(OUT / "rq2_era_split_detail_coefs.csv", index=False)

    # by-grade x era breakdown (simple spec only, to keep this tractable)
    print("\n--- by-grade x era breakdown (simple spec) ---")
    by_grade_rows = []
    for era_label, g_era in eras.items():
        for grade, g in g_era.groupby("grade"):
            if len(g) < 3000 or g["default"].nunique() < 2:
                continue
            try:
                _, out = fit(g, RACE_SIMPLE)
                coef, se, p = (
                    out.loc["pct_nonwhite", "coef"],
                    out.loc["pct_nonwhite", "std_err"],
                    out.loc["pct_nonwhite", "p_value"],
                )
                by_grade_rows.append(
                    {
                        "era": era_label,
                        "grade": grade,
                        "n": len(g),
                        "coef_pct_nonwhite": coef,
                        "std_err": se,
                        "p_value": p,
                    }
                )
                print(f"  [{era_label} / grade {grade}] n={len(g):,} coef={coef:.4f} p={p:.4g}")
            except Exception as e:
                print(f"  [warn] {era_label}/{grade} failed: {e}")
    pd.DataFrame(by_grade_rows).to_csv(OUT / "rq2_era_split_by_grade.csv", index=False)


if __name__ == "__main__":
    main()

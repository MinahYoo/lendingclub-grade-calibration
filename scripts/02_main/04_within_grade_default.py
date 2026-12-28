"""H2: 같은 세부등급 안에서 지역 인종구성과 부도의 관계 (논문 표 3, 4)."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 1_500_000  # fallback cap if the outcome sample is very large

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


def build_design(df, race_vars, grade_col):
    X = df[FIN_VARS + race_vars].copy()
    grade_dummies = pd.get_dummies(df[grade_col], prefix=grade_col, drop_first=True)
    year_dummies = pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True)
    state_dummies = pd.get_dummies(df["state"], prefix="state", drop_first=True)
    X = pd.concat([X, grade_dummies, year_dummies, state_dummies], axis=1)
    X = sm.add_constant(X, has_constant="add")
    return X.astype(float)


def fit_outcome_model(df, race_vars, grade_col, label):
    X = build_design(df, race_vars, grade_col)
    y = df["default"].astype(float)
    model = sm.GLM(y, X, family=sm.families.Binomial())
    result = model.fit(cov_type="cluster", cov_kwds={"groups": df["state"].values})

    out = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    ).loc[FIN_VARS + race_vars + ["const"]]
    out.to_csv(TABLES_DIR / f"stage2_{label}_coefs.csv")
    with open(TABLES_DIR / f"stage2_{label}_summary.txt", "w") as f:
        f.write(str(result.summary()))

    print(f"\n[{label}] n={len(df):,}  default_rate={y.mean():.1%}")
    print(out.to_string())
    return result, out


def fit_by_grade(df):
    rows = []
    for grade, g in df.groupby("grade"):
        if len(g) < 5000 or g["default"].nunique() < 2:
            print(f"  [skip] grade {grade}: n={len(g):,} (too small or no variation)")
            continue
        try:
            X = build_design(g, RACE_SIMPLE, "sub_grade")
            y = g["default"].astype(float)
            model = sm.GLM(y, X, family=sm.families.Binomial())
            result = model.fit(cov_type="cluster", cov_kwds={"groups": g["state"].values})
            coef = result.params["pct_nonwhite"]
            se = result.bse["pct_nonwhite"]
            p = result.pvalues["pct_nonwhite"]
            rows.append(
                {
                    "grade": grade,
                    "n": len(g),
                    "coef_pct_nonwhite": coef,
                    "std_err": se,
                    "p_value": p,
                }
            )
            print(
                f"  [grade {grade}] n={len(g):,} coef(pct_nonwhite)={coef:.4f} "
                f"(se={se:.4f}, p={p:.4f})"
            )
        except Exception as e:
            print(f"  [warn] grade {grade} failed: {e}")

    out = pd.DataFrame(rows).sort_values("grade")
    out.to_csv(TABLES_DIR / "stage2_by_grade_coefs.csv", index=False)
    return out


def main():
    df = pd.read_parquet(PROCESSED_DIR / "accepted_outcome.parquet")
    print(f"[load] accepted_outcome: {len(df):,} rows, default_rate={df['default'].mean():.1%}")

    required = FIN_VARS + RACE_DETAIL + ["pct_nonwhite", "state", "app_year", "grade", "sub_grade"]
    before = len(df)
    df = df.dropna(subset=required)
    print(
        f"[dropna] required regression vars: {before:,} -> {len(df):,} rows "
        f"({before - len(df):,} dropped)"
    )

    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
        print(f"[subsample] capped to {len(df):,} rows, random_state={RANDOM_STATE}")

    fit_outcome_model(df, RACE_SIMPLE, "sub_grade", "rq2_subgrade_simple")
    fit_outcome_model(df, RACE_DETAIL, "sub_grade", "rq2_subgrade_detail")
    fit_outcome_model(df, RACE_SIMPLE, "grade", "rq2_grade_simple")

    print("\n[by-grade subsample regressions]")
    fit_by_grade(df)


if __name__ == "__main__":
    main()

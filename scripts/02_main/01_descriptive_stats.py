"""승인 표본과 등급 표본의 기초통계."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N_LOGIT = 800_000
SUBSAMPLE_N_STAGE2 = 1_500_000

STAGE1_FIN_VARS = ["amount", "credit_score_proxy", "dti"]
STAGE2_FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]
RACE_VARS = ["pct_white", "pct_black", "pct_asian", "pct_native", "pct_hispanic", "pct_nonwhite"]
RACE_DETAIL = RACE_VARS[1:-1]
SES_VARS = [
    "median_hh_income",
    "poverty_rate",
    "unemployment_rate",
    "edu_bachelors_plus",
    "homeownership_rate",
]

PCTS = [0.25, 0.5, 0.75]


def describe_continuous(df, cols):
    desc = df[cols].describe(percentiles=PCTS).T
    desc = desc.rename(columns={"25%": "p25", "50%": "median", "75%": "p75"})
    return desc[["count", "mean", "std", "min", "p25", "median", "p75", "max"]]


def describe_binary(df, cols):
    rows = []
    for c in cols:
        rows.append({"count": df[c].count(), "mean": df[c].mean()})
    return pd.DataFrame(rows, index=cols)


def run_stage1():
    df = pd.read_parquet(PROCESSED_DIR / "approval_combined.parquet")
    required = STAGE1_FIN_VARS + RACE_DETAIL + ["pct_nonwhite", "state", "app_year"]
    df = df.dropna(subset=required)
    print(f"[stage1] dropna'd population n={len(df):,}")

    df = df.sample(n=min(SUBSAMPLE_N_LOGIT, len(df)), random_state=RANDOM_STATE)
    print(f"[stage1] logit analytic sample (matches 04's fit_logit) n={len(df):,}")

    cont = describe_continuous(df, STAGE1_FIN_VARS + RACE_VARS + SES_VARS)
    binary = describe_binary(df, ["approved"])
    out = pd.concat([binary, cont])
    out.to_csv(TABLES_DIR / "descriptive_stats_stage1_approval.csv")
    print(out.to_string())
    return out


def run_stage2():
    df = pd.read_parquet(PROCESSED_DIR / "accepted_outcome.parquet")
    required = (
        STAGE2_FIN_VARS + RACE_DETAIL + ["pct_nonwhite", "state", "app_year", "grade", "sub_grade"]
    )
    df = df.dropna(subset=required)
    print(f"[stage2] dropna'd population n={len(df):,}")

    if len(df) > SUBSAMPLE_N_STAGE2:
        df = df.sample(n=SUBSAMPLE_N_STAGE2, random_state=RANDOM_STATE)
    print(f"[stage2] analytic sample (matches 05's fit_outcome_model) n={len(df):,}")

    cont = describe_continuous(df, STAGE2_FIN_VARS + RACE_VARS + SES_VARS)
    binary = describe_binary(df, ["default"])
    out = pd.concat([binary, cont])
    out.to_csv(TABLES_DIR / "descriptive_stats_stage2_outcome.csv")
    print(out.to_string())

    grade_dist = df["grade"].value_counts(normalize=True).sort_index()
    grade_dist.to_csv(
        TABLES_DIR / "descriptive_stats_stage2_grade_distribution.csv", header=["share"]
    )
    print("\n[grade distribution]")
    print(grade_dist.to_string())
    return out


def main():
    run_stage1()
    print()
    run_stage2()


if __name__ == "__main__":
    main()

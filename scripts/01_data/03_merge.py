"""대출 자료에 zip3·연도별 인구 자료를 붙인다.

approval_combined  승인과 거절 신청 (H1)
accepted_outcome   상환이나 부도로 확정된 대출 (H2, H3)
accepted_priced    승인된 대출 전체 (H4)

2012년 이전 대출에는 2012년 인구 자료를 쓴다.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MIN_VINTAGE, MAX_VINTAGE = 2012, 2018

EMP_LENGTH_MAP_RE = re.compile(r"(\d+)")


def parse_emp_length(s):
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if s.lower() in ("n/a", "nan", ""):
        return np.nan
    if s.startswith("<"):
        return 0.0
    m = EMP_LENGTH_MAP_RE.search(s)
    return float(m.group(1)) if m else np.nan


def clip_vintage(years):
    return years.clip(lower=MIN_VINTAGE, upper=MAX_VINTAGE)


def log_step(label, before, after):
    print(f"  [{label}] {before:,} -> {after:,} rows ({before - after:,} dropped)")


def load_race_panel():
    panel = pd.read_parquet(PROCESSED_DIR / "zip3_race_panel.parquet")
    panel["zip3"] = panel["zip3"].astype(str).str.zfill(3)
    return panel


def build_accepted(race_panel):
    df = pd.read_parquet(PROCESSED_DIR / "accepted_raw.parquet")
    n0 = len(df)

    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)").astype(float)
    df["emp_length_years"] = df["emp_length"].apply(parse_emp_length)
    df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2

    outcome_status = {"Fully Paid": 0, "Charged Off": 1}
    df["default"] = df["loan_status"].map(outcome_status)
    df_outcome = df[df["loan_status"].isin(outcome_status.keys())].copy()
    log_step("restrict to Fully Paid / Charged Off (outcome sample)", n0, len(df_outcome))

    df["vintage"] = clip_vintage(df["issue_year"])
    df_outcome["vintage"] = clip_vintage(df_outcome["issue_year"])

    n_before = len(df)
    df_appr = df.merge(race_panel, on=["zip3", "vintage"], how="left")
    df_appr = df_appr[df_appr["pct_nonwhite"].notna()]
    log_step("merge race panel (approval sample)", n_before, len(df_appr))
    df_appr["approved"] = 1
    df_appr["amount"] = df_appr["loan_amnt"]
    df_appr["credit_score_proxy"] = df_appr["fico_avg"]
    df_appr["app_year"] = df_appr["issue_year"]
    df_appr["state"] = df_appr["addr_state"]

    n_before = len(df_outcome)
    df_outcome = df_outcome.merge(race_panel, on=["zip3", "vintage"], how="left")
    df_outcome = df_outcome[df_outcome["pct_nonwhite"].notna()]
    log_step("merge race panel (outcome sample)", n_before, len(df_outcome))
    df_outcome["amount"] = df_outcome["loan_amnt"]
    df_outcome["credit_score_proxy"] = df_outcome["fico_avg"]
    df_outcome["app_year"] = df_outcome["issue_year"]
    df_outcome["state"] = df_outcome["addr_state"]

    return df_appr, df_outcome


def build_rejected(race_panel):
    df = pd.read_parquet(PROCESSED_DIR / "rejected_raw.parquet")

    df["emp_length_years"] = df["emp_length"].apply(parse_emp_length)
    df["vintage"] = clip_vintage(df["application_year"])

    n_before = len(df)
    df = df.merge(race_panel, on=["zip3", "vintage"], how="left")
    df = df[df["pct_nonwhite"].notna()]
    log_step("merge race panel", n_before, len(df))

    df["approved"] = 0
    df["amount"] = df["amount_requested"]
    df["credit_score_proxy"] = df["risk_score"]
    df["app_year"] = df["application_year"]
    return df


SES_COLS = [
    "median_hh_income",
    "poverty_rate",
    "unemployment_rate",
    "edu_bachelors_plus",
    "homeownership_rate",
]

COMMON_COLS = [
    "approved",
    "amount",
    "credit_score_proxy",
    "dti",
    "emp_length_years",
    "zip3",
    "app_year",
    "state",
    "vintage",
    "pct_white",
    "pct_black",
    "pct_asian",
    "pct_native",
    "pct_hispanic",
    "pct_nonwhite",
    "total_pop",
    "n_zcta5_in_zip3",
] + SES_COLS


PRICED_COLS = [
    "grade",
    "sub_grade",
    "int_rate",
    "amount",
    "term_months",
    "credit_score_proxy",
    "dti",
    "emp_length_years",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "revol_util",
    "zip3",
    "app_year",
    "state",
    "vintage",
    "pct_white",
    "pct_black",
    "pct_asian",
    "pct_native",
    "pct_hispanic",
    "pct_nonwhite",
    "total_pop",
    "n_zcta5_in_zip3",
    "loan_status",
] + SES_COLS


def main():
    race_panel = load_race_panel()
    accepted_appr, accepted_outcome = build_accepted(race_panel)
    rejected = build_rejected(race_panel)

    priced = accepted_appr[PRICED_COLS].copy()
    before = len(priced)
    priced = priced.dropna(
        subset=["int_rate", "grade", "sub_grade", "credit_score_proxy", "dti", "pct_nonwhite"]
    )
    log_step("drop rows missing core pricing vars (accepted_priced)", before, len(priced))
    priced_path = PROCESSED_DIR / "accepted_priced.parquet"
    priced.to_parquet(priced_path, index=False)
    print(
        f"[ok] accepted_priced.parquet: {len(priced):,} rows (ALL accepted loans, any "
        f"status) -> {priced_path}"
    )

    accepted_common = accepted_appr[COMMON_COLS].copy()
    rejected_common = rejected[COMMON_COLS].copy()

    combined = pd.concat([accepted_common, rejected_common], ignore_index=True)
    before = len(combined)
    combined = combined.dropna(subset=["amount", "credit_score_proxy", "dti", "zip3", "app_year"])
    log_step("drop rows missing core financial vars (combined)", before, len(combined))

    combined_path = PROCESSED_DIR / "approval_combined.parquet"
    combined.to_parquet(combined_path, index=False)
    print(
        f"\n[ok] approval_combined.parquet: {len(combined):,} rows "
        f"({combined['approved'].mean():.1%} approved) -> {combined_path}"
    )

    outcome_cols = [
        "default",
        "grade",
        "sub_grade",
        "amount",
        "int_rate",
        "installment",
        "term_months",
        "credit_score_proxy",
        "dti",
        "emp_length_years",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "purpose",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_util",
        "total_acc",
        "application_type",
        "zip3",
        "app_year",
        "state",
        "vintage",
        "pct_white",
        "pct_black",
        "pct_asian",
        "pct_native",
        "pct_hispanic",
        "pct_nonwhite",
        "total_pop",
        "n_zcta5_in_zip3",
    ] + SES_COLS
    accepted_outcome = accepted_outcome[outcome_cols].copy()
    before = len(accepted_outcome)
    accepted_outcome = accepted_outcome.dropna(
        subset=["default", "grade", "credit_score_proxy", "dti"]
    )
    log_step("drop rows missing core outcome vars", before, len(accepted_outcome))

    outcome_path = PROCESSED_DIR / "accepted_outcome.parquet"
    accepted_outcome.to_parquet(outcome_path, index=False)
    print(
        f"[ok] accepted_outcome.parquet: {len(accepted_outcome):,} rows "
        f"(default rate {accepted_outcome['default'].mean():.1%}) -> {outcome_path}"
    )


if __name__ == "__main__":
    main()

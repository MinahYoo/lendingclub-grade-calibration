"""상환 중인 대출을 우측 절단으로 넣은 Cox 모형.

last_pymnt_d가 필요해 원자료 CSV를 다시 읽는다. 표준오차는 지역 군집을 반영하지 않는다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

CHUNKSIZE = 500_000
DTI_MIN, DTI_MAX = 0, 100
SURVIVAL_COLS = [
    "loan_amnt",
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "issue_d",
    "loan_status",
    "zip_code",
    "addr_state",
    "dti",
    "fico_range_low",
    "fico_range_high",
    "annual_inc",
    "revol_util",
    "issue_d",
    "last_pymnt_d",
]
VALID_STATUS = {
    "Fully Paid",
    "Charged Off",
    "Current",
    "Late (31-120 days)",
    "In Grace Period",
    "Late (16-30 days)",
    "Default",
}


def find_raw_csv():
    search_roots = [PROJECT_ROOT, Path.cwd(), Path.home() / "Downloads"]
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in ["accepted_2007_to_2018Q4.csv", "accepted_2007_to_2018q4.csv"]:
            for hit in root.rglob(pattern):
                if hit.is_file():
                    return hit
    raise SystemExit("[error] could not locate the raw accepted CSV")


def clean_chunk(df):
    df = df[df["loan_status"].isin(VALID_STATUS)].copy()
    df["zip3"] = df["zip_code"].astype(str).str.slice(0, 3)
    df = df[df["zip3"].str.match(r"^\d{3}$", na=False)]
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df = df[df["issue_d"].notna()]
    df["issue_year"] = df["issue_d"].dt.year
    df = df[df["dti"].between(DTI_MIN, DTI_MAX)]
    df["last_pymnt_d"] = pd.to_datetime(df["last_pymnt_d"], format="%b-%Y", errors="coerce")
    return df


def extract_survival_columns():
    out_path = PROCESSED_DIR / "accepted_survival_raw.parquet"
    if out_path.exists():
        print(f"[skip] {out_path.name} already exists, reusing")
        return out_path

    src = find_raw_csv()
    print(f"[extract] streaming {src} for survival-analysis columns...")
    import pyarrow as pa
    import pyarrow.parquet as pq

    writer = None
    total_in = total_out = 0
    for i, chunk in enumerate(
        pd.read_csv(src, usecols=SURVIVAL_COLS, chunksize=CHUNKSIZE, low_memory=False)
    ):
        total_in += len(chunk)
        chunk = clean_chunk(chunk)
        total_out += len(chunk)
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema)
        writer.write_table(table)
        if (i + 1) % 5 == 0:
            print(f"  ...{total_in:,} rows read so far")
    if writer is not None:
        writer.close()
    print(f"[ok] {total_in:,} rows read -> {total_out:,} rows kept -> {out_path}")
    return out_path


def main():
    raw_path = extract_survival_columns()

    df = pd.read_parquet(raw_path)
    print(f"[load] {len(df):,} rows with survival columns")

    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)").astype(float)
    df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    import re

    def parse_emp_length(s):
        if pd.isna(s):
            return np.nan
        s = str(s).strip()
        if s.lower() in ("n/a", "nan", ""):
            return np.nan
        if s.startswith("<"):
            return 0.0
        m = re.search(r"(\d+)", s)
        return float(m.group(1)) if m else np.nan

    df["emp_length_years"] = df["emp_length"].apply(parse_emp_length)

    months_diff = (df["last_pymnt_d"].dt.year - df["issue_d"].dt.year) * 12 + (
        df["last_pymnt_d"].dt.month - df["issue_d"].dt.month
    )
    df["duration_months"] = months_diff.fillna(0).clip(lower=0)
    df["event_default"] = (df["loan_status"] == "Charged Off").astype(int)

    # drop rows with implausible duration (> term, data artifacts)
    before = len(df)
    df = df[df["duration_months"] <= df["term_months"] + 1]
    df = df[df["duration_months"] >= 0]
    print(f"[filter] plausible duration: {before:,} -> {len(df):,} rows")

    df["vintage"] = df["issue_year"].clip(lower=2012, upper=2018)
    race_panel = pd.read_parquet(PROCESSED_DIR / "zip3_race_panel.parquet")
    race_panel["zip3"] = race_panel["zip3"].astype(str).str.zfill(3)
    df = df.merge(race_panel, on=["zip3", "vintage"], how="left")
    df = df[df["pct_nonwhite"].notna()]

    required = [
        "duration_months",
        "event_default",
        "fico_avg",
        "dti",
        "emp_length_years",
        "pct_nonwhite",
        "sub_grade",
        "addr_state",
        "issue_year",
        "annual_inc",
        "revol_util",
    ]
    before = len(df)
    df = df.dropna(subset=required)
    df = df[df["duration_months"] > 0]  # Cox requires positive duration
    print(f"[dropna] {before:,} -> {len(df):,} rows (positive duration required)")

    n_pool = len(df)
    n_events = df["event_default"].sum()
    n_censored = len(df) - n_events
    print(
        f"[sample] n={len(df):,}, events (charged off)={n_events:,}, "
        f"censored (paid off/still active)={n_censored:,} ({n_censored / len(df):.1%} censored)"
    )

    df.to_parquet(PROCESSED_DIR / "accepted_survival.parquet", index=False)

    SUBSAMPLE_N = 500_000
    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=42)
        print(f"[subsample] n={len(df):,} for Cox fit (computational tractability)")
    n_fit = len(df)

    from lifelines import CoxPHFitter

    cox_df = df[
        [
            "duration_months",
            "event_default",
            "pct_nonwhite",
            "fico_avg",
            "dti",
            "emp_length_years",
            "annual_inc",
            "revol_util",
            "sub_grade",
        ]
    ].copy()
    cph = CoxPHFitter(penalizer=0.001)
    cph.fit(
        cox_df,
        duration_col="duration_months",
        event_col="event_default",
        strata=["sub_grade"],
        robust=True,
    )

    print("\n--- Cox PH summary ---")
    print(cph.summary[["coef", "exp(coef)", "se(coef)", "p"]])

    summary = cph.summary[["coef", "exp(coef)", "se(coef)", "p"]].reset_index()
    summary.columns = ["variable", "coef_log_hazard", "hazard_ratio", "se", "p_value"]
    summary.insert(0, "n_fit", n_fit)
    summary.insert(0, "n_pool", n_pool)
    summary.to_csv(OUT / "rq2_survival_cox_summary.csv", index=False)


if __name__ == "__main__":
    main()

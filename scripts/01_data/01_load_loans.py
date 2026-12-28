"""Kaggle의 승인·거절 CSV에서 필요한 열만 읽어 parquet으로 저장한다.

DTI가 0~100%를 벗어난 행은 입력 오류로 보고 뺀다.
"""

import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ACCEPTED_PATTERNS = ["accepted_2007_to_2018Q4.csv", "accepted_2007_to_2018q4.csv"]
REJECTED_PATTERNS = ["rejected_2007_to_2018Q4.csv", "rejected_2007_to_2018q4.csv"]

ACCEPTED_COLS = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "zip_code",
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
]

REJECTED_COLS = [
    "Amount Requested",
    "Application Date",
    "Risk_Score",
    "Debt-To-Income Ratio",
    "Zip Code",
    "State",
    "Employment Length",
    "Policy Code",
]

CHUNKSIZE = 500_000


def find_file(patterns, search_roots):
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in patterns:
            for hit in root.rglob(pattern):
                if hit.is_file():
                    return hit
    return None


def locate_sources():
    search_roots = [Path.cwd(), Path.home() / "Downloads"]
    accepted = find_file(ACCEPTED_PATTERNS, search_roots)
    rejected = find_file(REJECTED_PATTERNS, search_roots)

    if accepted is None or rejected is None:
        print("[error] Could not locate the LendingClub CSVs automatically.")
        print(f"  accepted found: {accepted}")
        print(f"  rejected found: {rejected}")
        print("Please provide the exact paths and re-run.")
        sys.exit(1)

    print(f"[ok] accepted source: {accepted}")
    print(f"[ok] rejected source: {rejected}")
    return accepted, rejected


def clean_zip3(series):
    return series.astype(str).str.slice(0, 3)


def stream_to_parquet(csv_path, usecols, out_path, clean_fn, chunksize=CHUNKSIZE):
    writer = None
    total_in = 0
    total_out = 0
    n_chunks = 0
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False):
        n_chunks += 1
        total_in += len(chunk)
        chunk = clean_fn(chunk)
        total_out += len(chunk)
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema)
        writer.write_table(table)
        if n_chunks % 5 == 0:
            print(f"  ...{total_in:,} rows read so far ({out_path.name})")
    if writer is not None:
        writer.close()
    print(
        f"[ok] {out_path.name}: {total_in:,} rows read -> {total_out:,} rows kept "
        f"({total_in - total_out:,} dropped)"
    )


DTI_MIN, DTI_MAX = 0, 100  # %


def clean_accepted_chunk(df):
    before = len(df)
    valid_status = {
        "Fully Paid",
        "Charged Off",
        "Current",
        "Late (31-120 days)",
        "In Grace Period",
        "Late (16-30 days)",
        "Default",
    }
    df = df[df["loan_status"].isin(valid_status)].copy()
    df["zip3"] = clean_zip3(df["zip_code"])
    df = df[df["zip3"].str.match(r"^\d{3}$", na=False)]
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df = df[df["issue_d"].notna()]
    df["issue_year"] = df["issue_d"].dt.year
    df = df[df["dti"].between(DTI_MIN, DTI_MAX)]
    dropped = before - len(df)
    if dropped:
        pass
    return df


def clean_rejected_chunk(df):
    before = len(df)
    df = df.rename(
        columns={
            "Amount Requested": "amount_requested",
            "Application Date": "application_date",
            "Risk_Score": "risk_score",
            "Debt-To-Income Ratio": "dti_pct_str",
            "Zip Code": "zip_code",
            "State": "state",
            "Employment Length": "emp_length",
            "Policy Code": "policy_code",
        }
    )
    df["zip3"] = clean_zip3(df["zip_code"])
    df = df[df["zip3"].str.match(r"^\d{3}$", na=False)]
    df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")
    df = df[df["application_date"].notna()]
    df["application_year"] = df["application_date"].dt.year
    df["dti"] = df["dti_pct_str"].astype(str).str.rstrip("%").replace("nan", pd.NA)
    df["dti"] = pd.to_numeric(df["dti"], errors="coerce")
    df = df.drop(columns=["dti_pct_str"])
    df = df[df["dti"].between(DTI_MIN, DTI_MAX)]
    dropped = before - len(df)
    if dropped:
        pass
    return df


def main():
    accepted_src, rejected_src = locate_sources()

    print("\n--- accepted ---")
    stream_to_parquet(
        accepted_src,
        ACCEPTED_COLS,
        PROCESSED_DIR / "accepted_raw.parquet",
        clean_accepted_chunk,
    )

    print("\n--- rejected ---")
    stream_to_parquet(
        rejected_src,
        REJECTED_COLS,
        PROCESSED_DIR / "rejected_raw.parquet",
        clean_rejected_chunk,
    )


if __name__ == "__main__":
    main()

"""논문 그림 4(b): 대출 실행 연도별로 상환 완료나 부도로 확정된 대출의 비율.

입력: data/processed/accepted_raw.parquet
출력: output/tables/resolved_share_by_year.csv
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "output" / "tables"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(
        PROJECT_ROOT / "data/processed/accepted_raw.parquet", columns=["issue_year", "loan_status"]
    )
    df["resolved"] = df["loan_status"].isin(["Fully Paid", "Charged Off"])
    out = df.groupby("issue_year")["resolved"].agg(n_total="size", n_resolved="sum")
    out["pct_resolved"] = 100 * out["n_resolved"] / out["n_total"]
    out.to_csv(OUT / "resolved_share_by_year.csv")
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()

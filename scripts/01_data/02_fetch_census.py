"""ACS 5개년 추정치(2012~2018년)를 ZCTA 단위로 받아 zip3로 집계한다.

인종은 서로 겹치지 않는 B03002 표를 쓰고, 각 비율은 그 분모 인구로 가중평균한다.
"""

import os
import time
from pathlib import Path

import pandas as pd
from census import Census
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

load_dotenv(PROJECT_ROOT / ".env")
API_KEY = os.getenv("CENSUS_API_KEY")
if not API_KEY:
    raise SystemExit("[error] CENSUS_API_KEY not set in .env -- run 00_setup.py first")

VINTAGES = [2012, 2013, 2014, 2015, 2016, 2017, 2018]

FIELDS = (
    "NAME",
    # B03002: mutually-exclusive race x Hispanic-origin categories
    "B03002_001E",  # total pop
    "B03002_003E",  # NH White alone
    "B03002_004E",  # NH Black alone
    "B03002_005E",  # NH AIAN alone
    "B03002_006E",  # NH Asian alone
    "B03002_012E",
    # area socioeconomic controls
    "B19013_001E",  # median household income
    "B17001_001E",
    "B17001_002E",  # poverty universe, below poverty
    "B23025_002E",
    "B23025_005E",  # labor force, unemployed
    "B15003_001E",
    "B15003_022E",
    "B15003_023E",
    "B15003_024E",
    "B15003_025E",  # education 25+
    "B25003_001E",
    "B25003_002E",  # occupied housing units, owner-occupied
)


def fetch_vintage(c, year, retries=3):
    for attempt in range(1, retries + 1):
        try:
            rows = c.acs5.get(FIELDS, {"for": "zip code tabulation area:*"}, year=year)
            df = pd.DataFrame(rows)
            df["vintage"] = year
            return df
        except Exception as e:
            print(f"  [warn] vintage {year} attempt {attempt}/{retries} failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to fetch ACS5 vintage {year} after {retries} attempts")


def main():
    c = Census(API_KEY)
    frames = []
    for year in VINTAGES:
        print(
            f"[fetch] ACS5 {year} (covers {year - 4}-{year}), zcta level "
            f"(B03002 race/ethnicity + SES controls)..."
        )
        df = fetch_vintage(c, year)
        print(f"  [ok] {len(df):,} ZCTAs")
        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.rename(
        columns={
            "zip code tabulation area": "zip5",
            "B03002_001E": "total_pop_race",
            "B03002_003E": "nh_white_pop",
            "B03002_004E": "nh_black_pop",
            "B03002_005E": "nh_native_pop",
            "B03002_006E": "nh_asian_pop",
            "B03002_012E": "hispanic_pop",
            "B19013_001E": "median_hh_income",
            "B17001_001E": "poverty_universe",
            "B17001_002E": "poverty_count",
            "B23025_002E": "labor_force",
            "B23025_005E": "unemployed",
            "B15003_001E": "edu_universe_25plus",
            "B15003_022E": "edu_bachelors",
            "B15003_023E": "edu_masters",
            "B15003_024E": "edu_professional",
            "B15003_025E": "edu_doctorate",
            "B25003_001E": "housing_units_occupied",
            "B25003_002E": "housing_units_owner",
        }
    )

    num_cols = [c for c in panel.columns if c not in ("NAME", "zip5", "vintage", "state")]
    for col in num_cols:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")

    # ACS는 산출할 수 없는 중위소득을 -666666666으로 적는다
    n_sentinel = (panel["median_hh_income"] < 0).sum()
    if n_sentinel:
        print(
            f"  [fix] median_hh_income: {n_sentinel:,} ZCTAs have the ACS "
            f"'not computed' sentinel (-666666666) -> set to NaN"
        )
        panel.loc[panel["median_hh_income"] < 0, "median_hh_income"] = pd.NA

    panel = panel[panel["total_pop_race"] > 0].copy()

    # mutually-exclusive race/ethnicity shares (B03002)
    panel["pct_white"] = panel["nh_white_pop"] / panel["total_pop_race"]
    panel["pct_black"] = panel["nh_black_pop"] / panel["total_pop_race"]
    panel["pct_native"] = panel["nh_native_pop"] / panel["total_pop_race"]
    panel["pct_asian"] = panel["nh_asian_pop"] / panel["total_pop_race"]
    panel["pct_hispanic"] = panel["hispanic_pop"] / panel["total_pop_race"]
    panel["pct_nonwhite"] = 1 - panel["pct_white"]

    # area socioeconomic shares
    panel["poverty_rate"] = panel["poverty_count"] / panel["poverty_universe"].replace(0, pd.NA)
    panel["unemployment_rate"] = panel["unemployed"] / panel["labor_force"].replace(0, pd.NA)
    panel["edu_bachelors_plus"] = panel[
        ["edu_bachelors", "edu_masters", "edu_professional", "edu_doctorate"]
    ].sum(axis=1) / panel["edu_universe_25plus"].replace(0, pd.NA)
    panel["homeownership_rate"] = panel["housing_units_owner"] / panel[
        "housing_units_occupied"
    ].replace(0, pd.NA)

    panel["zip3"] = panel["zip5"].astype(str).str.slice(0, 3)

    panel.to_parquet(PROCESSED_DIR / "zip5_race_panel.parquet", index=False)
    print(f"[ok] zip5 panel: {len(panel):,} rows -> data/processed/zip5_race_panel.parquet")

    # population-weighted zip3 aggregation, per (zip3, vintage)
    def wavg(group, value_col, weight_col):
        w = group[weight_col]
        v = group[value_col]
        mask = v.notna() & w.notna()
        w, v = w[mask], v[mask]
        wsum = w.sum()
        return (v * w).sum() / wsum if wsum else float("nan")

    agg_rows = []
    for (zip3, vintage), g in panel.groupby(["zip3", "vintage"]):
        agg_rows.append(
            {
                "zip3": zip3,
                "vintage": vintage,
                "total_pop": g["total_pop_race"].sum(),
                "n_zcta5_in_zip3": len(g),
                "pct_white": wavg(g, "pct_white", "total_pop_race"),
                "pct_black": wavg(g, "pct_black", "total_pop_race"),
                "pct_native": wavg(g, "pct_native", "total_pop_race"),
                "pct_asian": wavg(g, "pct_asian", "total_pop_race"),
                "pct_hispanic": wavg(g, "pct_hispanic", "total_pop_race"),
                "pct_nonwhite": wavg(g, "pct_nonwhite", "total_pop_race"),
                "median_hh_income": wavg(g, "median_hh_income", "total_pop_race"),
                "poverty_rate": wavg(g, "poverty_rate", "poverty_universe"),
                "unemployment_rate": wavg(g, "unemployment_rate", "labor_force"),
                "edu_bachelors_plus": wavg(g, "edu_bachelors_plus", "edu_universe_25plus"),
                "homeownership_rate": wavg(g, "homeownership_rate", "housing_units_occupied"),
            }
        )
    zip3_panel = pd.DataFrame(agg_rows)
    zip3_panel.to_parquet(PROCESSED_DIR / "zip3_race_panel.parquet", index=False)
    print(
        f"[ok] zip3 panel: {len(zip3_panel):,} rows (zip3 x vintage) -> "
        f"data/processed/zip3_race_panel.parquet"
    )


if __name__ == "__main__":
    main()

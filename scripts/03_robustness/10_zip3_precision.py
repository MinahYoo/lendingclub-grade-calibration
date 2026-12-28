"""zip3 내부의 인종구성 분산과 인구 집중도에 따른 H2 계수."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 1_000_000
FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]


def build_precision_measures():
    zip5 = pd.read_parquet(
        PROCESSED_DIR / "zip5_race_panel.parquet",
        columns=["zip3", "vintage", "pct_nonwhite", "total_pop_race"],
    ).dropna(subset=["pct_nonwhite", "total_pop_race"])
    zip5 = zip5[zip5["total_pop_race"] > 0]

    rows = []
    for (zip3, vintage), g in zip5.groupby(["zip3", "vintage"]):
        w = g["total_pop_race"]
        x = g["pct_nonwhite"]
        wsum = w.sum()
        wmean = (x * w).sum() / wsum
        within_var = ((x - wmean) ** 2 * w).sum() / wsum  # population-weighted variance
        herfindahl = ((w / wsum) ** 2).sum()  # population concentration, 1/n_equal <= H <= 1
        rows.append(
            {
                "zip3": zip3,
                "vintage": vintage,
                "within_zip3_race_var": within_var,
                "herfindahl_pop_concentration": herfindahl,
                "n_zcta5": len(g),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "stage7_zip3_precision_measures.csv", index=False)
    print(f"[ok] computed precision measures for {len(out):,} zip3 x vintage cells")
    print(out[["within_zip3_race_var", "herfindahl_pop_concentration", "n_zcta5"]].describe())
    return out


def build_design(df):
    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    parts = [
        X,
        pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
        pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
        pd.get_dummies(df["state"], prefix="state", drop_first=True),
    ]
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df):
    X = build_design(df)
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
    precision = build_precision_measures()

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["zip3", "vintage", "default", "sub_grade"]
        + FIN_VARS
        + ["pct_nonwhite", "state", "app_year"],
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade"]
    df = df.dropna(subset=required)
    df = df.merge(precision, on=["zip3", "vintage"], how="left")
    df = df.dropna(subset=["within_zip3_race_var", "herfindahl_pop_concentration"])
    print(f"[merge] n={len(df):,} rows with precision measures attached")

    rows = []
    for measure, label_lo, label_hi in [
        (
            "within_zip3_race_var",
            "low internal race variance (more homogeneous)",
            "high internal race variance (more heterogeneous)",
        ),
        (
            "herfindahl_pop_concentration",
            "low concentration (population spread across many ZCTAs)",
            "high concentration (population concentrated in few ZCTAs)",
        ),
    ]:
        med = df[measure].median()
        for label, mask in [(label_lo, df[measure] <= med), (label_hi, df[measure] > med)]:
            sub = df[mask]
            if len(sub) > SUBSAMPLE_N:
                sub = sub.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
            coef, se, p = fit(sub)
            rows.append(
                {
                    "measure": measure,
                    "split": label,
                    "n": len(sub),
                    "coef_pct_nonwhite": coef,
                    "std_err": se,
                    "p_value": p,
                }
            )
            print(f"  [{measure} | {label}] n={len(sub):,} coef={coef:.4f} se={se:.4f} p={p:.4g}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rq2_by_zip3_precision_measure.csv", index=False)


if __name__ == "__main__":
    main()

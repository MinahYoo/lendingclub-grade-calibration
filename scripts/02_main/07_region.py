"""H5: H2 계수의 지역별 차이와 상호작용 검정."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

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

REGION_MAP = {
    "CT": "Northeast",
    "ME": "Northeast",
    "MA": "Northeast",
    "NH": "Northeast",
    "RI": "Northeast",
    "VT": "Northeast",
    "NJ": "Northeast",
    "NY": "Northeast",
    "PA": "Northeast",
    "IL": "Midwest",
    "IN": "Midwest",
    "MI": "Midwest",
    "OH": "Midwest",
    "WI": "Midwest",
    "IA": "Midwest",
    "KS": "Midwest",
    "MN": "Midwest",
    "MO": "Midwest",
    "NE": "Midwest",
    "ND": "Midwest",
    "SD": "Midwest",
    "DE": "South",
    "FL": "South",
    "GA": "South",
    "MD": "South",
    "NC": "South",
    "SC": "South",
    "VA": "South",
    "DC": "South",
    "WV": "South",
    "AL": "South",
    "KY": "South",
    "MS": "South",
    "TN": "South",
    "AR": "South",
    "LA": "South",
    "OK": "South",
    "TX": "South",
    "AZ": "West",
    "CO": "West",
    "ID": "West",
    "MT": "West",
    "NV": "West",
    "NM": "West",
    "UT": "West",
    "WY": "West",
    "AK": "West",
    "CA": "West",
    "HI": "West",
    "OR": "West",
    "WA": "West",
}


def build_design(df, extra_dummy_cols=()):
    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    parts = [X]
    parts.append(pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True))
    parts.append(pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True))
    for col in extra_dummy_cols:
        parts.append(pd.get_dummies(df[col], prefix=col, drop_first=True))
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit_one(df, cluster_col, extra_dummy_cols=()):
    X = build_design(df, extra_dummy_cols)
    y = df["default"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df[cluster_col].values}
    )
    return (
        result.params["pct_nonwhite"],
        result.bse["pct_nonwhite"],
        result.pvalues["pct_nonwhite"],
    )


def fit_region_interaction(df):
    region_dummies = pd.get_dummies(df["region"], prefix="region", drop_first=True)
    interactions = region_dummies.mul(df["pct_nonwhite"], axis=0)
    interactions.columns = [f"pct_nonwhite_x_{c}" for c in region_dummies.columns]

    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    parts = [
        X,
        region_dummies,
        interactions,
        pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
        pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
    ]
    Xfull = pd.concat(parts, axis=1)
    Xfull = sm.add_constant(Xfull, has_constant="add").astype(float)
    y = df["default"].astype(float)

    result = sm.GLM(y, Xfull, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )

    interaction_names = list(interactions.columns)
    coef_rows = [
        {
            "term": t,
            "coef": result.params[t],
            "std_err": result.bse[t],
            "p_value": result.pvalues[t],
        }
        for t in interaction_names
    ]
    coef_df = pd.DataFrame(coef_rows)

    # joint Wald test: H0 all interaction coefs = 0
    R = pd.DataFrame(0.0, index=interaction_names, columns=Xfull.columns)
    for t in interaction_names:
        R.loc[t, t] = 1.0
    wald = result.wald_test(R.values, scalar=True)
    joint_df = pd.DataFrame(
        [
            {
                "test": "H0: all region x pct_nonwhite interactions = 0",
                "statistic": float(wald.statistic),
                "df_num": len(interaction_names),
                "p_value": float(wald.pvalue),
            }
        ]
    )
    return coef_df, joint_df


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "zip3", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] required regression vars: {before:,} -> {len(df):,} rows")

    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
        print(f"[subsample] capped to {len(df):,} rows, random_state={RANDOM_STATE}")

    # by zip3 minority-share tercile
    print("\n--- by zip3 minority-share (pct_nonwhite) tercile ---")
    zip3_level = df.groupby("zip3")["pct_nonwhite"].mean()
    terciles = pd.qcut(zip3_level, 3, labels=["low", "mid", "high"])
    df["mshare_tercile"] = df["zip3"].map(terciles)

    rows_a = []
    for tercile, g in df.groupby("mshare_tercile", observed=True):
        if len(g) < 5000 or g["default"].nunique() < 2:
            print(f"  [skip] {tercile}: n={len(g):,}")
            continue
        coef, se, p = fit_one(g, "state")
        rows_a.append(
            {
                "mshare_tercile": tercile,
                "n": len(g),
                "coef_pct_nonwhite": coef,
                "std_err": se,
                "p_value": p,
                "zip3_range": f"[{zip3_level[terciles == tercile].min():.3f}, "
                f"{zip3_level[terciles == tercile].max():.3f}]",
            }
        )
        print(f"  [{tercile}] n={len(g):,} coef={coef:.4f} se={se:.4f} p={p:.4g}")
    out_a = pd.DataFrame(rows_a)
    out_a.to_csv(TABLES_DIR / "stage5_rq5_by_minority_tercile.csv", index=False)

    # by census region
    print("\n--- by census region ---")
    df["region"] = df["state"].map(REGION_MAP)
    unmapped = df["region"].isna().sum()
    if unmapped:
        pass
    df_region = df.dropna(subset=["region"])

    rows_b = []
    for region, g in df_region.groupby("region"):
        if len(g) < 5000 or g["default"].nunique() < 2:
            print(f"  [skip] {region}: n={len(g):,}")
            continue
        coef, se, p = fit_one(g, "state")
        rows_b.append(
            {"region": region, "n": len(g), "coef_pct_nonwhite": coef, "std_err": se, "p_value": p}
        )
        print(f"  [{region}] n={len(g):,} coef={coef:.4f} se={se:.4f} p={p:.4g}")
    out_b = pd.DataFrame(rows_b)
    out_b.to_csv(TABLES_DIR / "stage5_rq5_by_region.csv", index=False)

    # formal interaction test: does the effect actually differ by region?
    print("\n--- pooled model: region x pct_nonwhite interaction + joint Wald test ---")
    coef_df, joint_df = fit_region_interaction(df_region)
    coef_df.to_csv(TABLES_DIR / "stage5_rq5_region_interaction_coefs.csv", index=False)
    joint_df.to_csv(TABLES_DIR / "stage5_rq5_region_interaction_joint_test.csv", index=False)
    print(coef_df.to_string(index=False))
    print(joint_df.to_string(index=False))


if __name__ == "__main__":
    main()

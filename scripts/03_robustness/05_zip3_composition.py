"""인종구성이 치우친 zip3와 섞인 zip3, 5분위별 H2 계수."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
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

HOMOGENEOUS_THRESHOLD = 0.10  # pct_nonwhite <= this OR >= 1-this
MIXED_BAND = (0.40, 0.60)


def build_design(df):
    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    parts = [X]
    parts.append(pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True))
    parts.append(pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True))
    parts.append(pd.get_dummies(df["state"], prefix="state", drop_first=True))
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

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "zip3", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] {before:,} -> {len(df):,} rows")

    homogeneous = df[
        (df["pct_nonwhite"] <= HOMOGENEOUS_THRESHOLD)
        | (df["pct_nonwhite"] >= 1 - HOMOGENEOUS_THRESHOLD)
    ]
    mixed = df[(df["pct_nonwhite"] >= MIXED_BAND[0]) & (df["pct_nonwhite"] <= MIXED_BAND[1])]
    print(
        f"[split] homogeneous zip3s (pct_nonwhite<={HOMOGENEOUS_THRESHOLD} or "
        f">={1 - HOMOGENEOUS_THRESHOLD}): {len(homogeneous):,} rows "
        f"({len(homogeneous) / len(df):.1%} of sample)"
    )
    print(
        f"[split] mixed zip3s (pct_nonwhite in {MIXED_BAND}): {len(mixed):,} rows "
        f"({len(mixed) / len(df):.1%} of sample)"
    )

    rows = []
    for label, sub in [
        ("full sample", df),
        ("homogeneous zip3s (<=10% or >=90% one group)", homogeneous),
        ("mixed zip3s (40-60% split)", mixed),
    ]:
        if len(sub) > SUBSAMPLE_N:
            sub = sub.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
        coef, se, p = fit(sub)
        rows.append(
            {"subset": label, "n": len(sub), "coef_pct_nonwhite": coef, "std_err": se, "p_value": p}
        )
        print(f"  [{label}] n={len(sub):,} coef={coef:.4f} se={se:.4f} p={p:.4g}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "ecological_fallacy_homogeneity_split.csv", index=False)

    # quintile breakdown
    df_q = df.sample(n=min(SUBSAMPLE_N, len(df)), random_state=RANDOM_STATE).copy()
    df_q["q"] = pd.qcut(
        df_q["pct_nonwhite"], 5, labels=["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"], duplicates="drop"
    )
    q_rows = []
    for q in ["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"]:
        g = df_q[df_q["q"] == q]
        coef, se, p = fit(g)
        rng = (g["pct_nonwhite"].min(), g["pct_nonwhite"].max())
        q_rows.append(
            {
                "quintile": q,
                "pct_nonwhite_range": f"{rng[0]:.3f}-{rng[1]:.3f}",
                "n": len(g),
                "coef": coef,
                "std_err": se,
                "p_value": p,
            }
        )
        print(f"  [{q}] range={rng[0]:.3f}-{rng[1]:.3f} n={len(g):,} coef={coef:.4f} p={p:.4g}")
    pd.DataFrame(q_rows).to_csv(OUT / "ecological_fallacy_quintile_breakdown.csv", index=False)

    # quadratic specification
    df_quad = df_q.copy()
    df_quad["pct_nonwhite_sq"] = df_quad["pct_nonwhite"] ** 2
    X = df_quad[FIN_VARS + ["pct_nonwhite", "pct_nonwhite_sq"]].copy()
    X = pd.concat(
        [
            X,
            pd.get_dummies(df_quad["sub_grade"], prefix="sub_grade", drop_first=True),
            pd.get_dummies(df_quad["app_year"].astype(int), prefix="year", drop_first=True),
            pd.get_dummies(df_quad["state"], prefix="state", drop_first=True),
        ],
        axis=1,
    )
    X = sm.add_constant(X, has_constant="add").astype(float)
    y = df_quad["default"].astype(float)
    res_quad = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df_quad["state"].values}
    )
    print(
        f"  pct_nonwhite: coef={res_quad.params['pct_nonwhite']:.4f} "
        f"p={res_quad.pvalues['pct_nonwhite']:.4g}"
    )
    print(
        f"  pct_nonwhite_sq: coef={res_quad.params['pct_nonwhite_sq']:.4f} "
        f"p={res_quad.pvalues['pct_nonwhite_sq']:.4g}"
    )
    pd.DataFrame(
        [
            {
                "term": "pct_nonwhite",
                "coef": res_quad.params["pct_nonwhite"],
                "std_err": res_quad.bse["pct_nonwhite"],
                "p_value": res_quad.pvalues["pct_nonwhite"],
            },
            {
                "term": "pct_nonwhite_sq",
                "coef": res_quad.params["pct_nonwhite_sq"],
                "std_err": res_quad.bse["pct_nonwhite_sq"],
                "p_value": res_quad.pvalues["pct_nonwhite_sq"],
            },
        ]
    ).to_csv(OUT / "ecological_fallacy_quadratic_spec.csv", index=False)


if __name__ == "__main__":
    main()

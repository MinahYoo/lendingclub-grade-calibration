"""H2의 비선형성 검정과 평균한계효과 (100만 건 표본)."""

from pathlib import Path

import numpy as np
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
KNOT = 0.40


def base_parts(df):
    return [
        pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
        pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
        pd.get_dummies(df["state"], prefix="state", drop_first=True),
    ]


def fit_glm(X, y, cluster):
    X = sm.add_constant(X, has_constant="add").astype(float)
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": cluster.values}
    )


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    df = df.dropna(subset=required)
    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
    print(f"[sample] n={len(df):,}")
    y = df["default"].astype(float)

    # encompassing test: linear + quintile dummies, joint Wald
    print("\n--- (a) encompassing test: linear pct_nonwhite + quintile dummies ---")
    quintiles = pd.qcut(
        df["pct_nonwhite"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop"
    )
    q_dummies = pd.get_dummies(quintiles, prefix="q", drop_first=True)  # Q2..Q5 vs Q1
    X_enc = pd.concat([df[FIN_VARS + ["pct_nonwhite"]], q_dummies] + base_parts(df), axis=1)
    res_enc = fit_glm(X_enc, y, df["state"])

    q_terms = list(q_dummies.columns)
    Xfull = sm.add_constant(X_enc, has_constant="add").astype(float)
    R = pd.DataFrame(0.0, index=q_terms, columns=Xfull.columns)
    for t in q_terms:
        R.loc[t, t] = 1.0
    wald = res_enc.wald_test(R.values, scalar=True)
    print("  H0: all quintile-dummy coefficients (beyond linear term) = 0")
    print(f"  Wald stat={float(wald.statistic):.3f}, df={len(q_terms)}, p={float(wald.pvalue):.4g}")
    pd.DataFrame(
        [
            {
                "test": "quintile dummies jointly zero, beyond linear pct_nonwhite term",
                "wald_statistic": float(wald.statistic),
                "df": len(q_terms),
                "p_value": float(wald.pvalue),
                "linear_term_coef": res_enc.params["pct_nonwhite"],
                "linear_term_p": res_enc.pvalues["pct_nonwhite"],
            }
        ]
    ).to_csv(OUT / "rq2_nonlinearity_encompassing_test.csv", index=False)

    # single-knot piecewise-linear spline at pct_nonwhite=0.40
    print(f"\n--- (b) piecewise-linear spline, knot at pct_nonwhite={KNOT} ---")
    df_spline = df.copy()
    df_spline["above_knot"] = (df_spline["pct_nonwhite"] > KNOT).astype(float)
    df_spline["pct_nonwhite_above"] = np.maximum(df_spline["pct_nonwhite"] - KNOT, 0)
    X_spline = pd.concat(
        [df_spline[FIN_VARS + ["pct_nonwhite", "pct_nonwhite_above"]]] + base_parts(df_spline),
        axis=1,
    )
    res_spline = fit_glm(X_spline, y, df_spline["state"])
    below_slope = res_spline.params["pct_nonwhite"]
    kink = res_spline.params["pct_nonwhite_above"]
    above_slope = below_slope + kink
    print(f"  slope below knot: {below_slope:.4f} (p={res_spline.pvalues['pct_nonwhite']:.4g})")
    print(f"  slope change at knot: {kink:.4f} (p={res_spline.pvalues['pct_nonwhite_above']:.4g})")
    print(f"  slope above knot: {above_slope:.4f}")
    pd.DataFrame(
        [
            {
                "knot": KNOT,
                "slope_below": below_slope,
                "slope_below_p": res_spline.pvalues["pct_nonwhite"],
                "slope_change_at_knot": kink,
                "slope_change_p": res_spline.pvalues["pct_nonwhite_above"],
                "slope_above": above_slope,
            }
        ]
    ).to_csv(OUT / "rq2_nonlinearity_spline_knot040.csv", index=False)

    print("\n--- effect size: average marginal effects (linear pooled model) ---")
    X_lin = pd.concat([df[FIN_VARS + ["pct_nonwhite"]]] + base_parts(df), axis=1)
    res_lin = fit_glm(X_lin, y, df["state"])

    p_hat = res_lin.fittedvalues
    avg_density = float((p_hat * (1 - p_hat)).mean())
    beta_pnw = res_lin.params["pct_nonwhite"]
    se_beta_pnw = res_lin.bse["pct_nonwhite"]
    ame_per_unit = beta_pnw * avg_density
    ame_se = se_beta_pnw * avg_density  # delta-method approx, treating avg_density as fixed

    iqr = df["pct_nonwhite"].quantile(0.75) - df["pct_nonwhite"].quantile(0.25)
    odds_ratio = float(np.exp(res_lin.params["pct_nonwhite"]))

    ame_table = pd.DataFrame(
        [
            {
                "quantity": "coefficient (log-odds, full 0->1 range)",
                "value": res_lin.params["pct_nonwhite"],
                "note": "",
            },
            {"quantity": "odds ratio (full 0->1 range)", "value": odds_ratio, "note": ""},
            {
                "quantity": "AME per 1-unit (0->100%) change in pct_nonwhite",
                "value": ame_per_unit,
                "note": f"se={ame_se:.5f}",
            },
            {
                "quantity": "AME for a 10 percentage-point increase in pct_nonwhite",
                "value": ame_per_unit * 0.10,
                "note": "probability-point change in default risk",
            },
            {
                "quantity": "AME for an IQR increase in pct_nonwhite",
                "value": ame_per_unit * iqr,
                "note": f"IQR={iqr:.4f}",
            },
        ]
    )
    print(ame_table.to_string(index=False))
    ame_table.to_csv(OUT / "rq2_effect_size_ame.csv", index=False)


if __name__ == "__main__":
    main()

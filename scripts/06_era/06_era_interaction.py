"""시기별 기울기가 같은지 검정한다."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]


def era_label(year):
    if 2012 <= year <= 2014:
        return "pre"
    if 2015 <= year <= 2016:
        return "y1516"
    if year >= 2017:
        return "y1718"
    return None


def main():
    cols = ["default", "sub_grade", "app_year", "state", "pct_nonwhite"] + FIN_VARS
    df = pd.read_parquet(PROCESSED_DIR / "accepted_outcome.parquet", columns=cols)
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    df["era"] = df["app_year"].astype(int).apply(era_label)
    df = df.dropna(subset=["era"])
    print(f"[dropna + era window] {before:,} -> {len(df):,} rows")
    print(df["era"].value_counts())

    X = df[FIN_VARS].copy()
    era_dummies = pd.get_dummies(df["era"])  # no drop_first: build full interaction set
    for era in era_dummies.columns:
        X[f"pct_nonwhite_x_era_{era}"] = df["pct_nonwhite"] * era_dummies[era]
    X = pd.concat(
        [
            X,
            pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
            pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
            pd.get_dummies(df["state"], prefix="state", drop_first=True),
        ],
        axis=1,
    )
    X = sm.add_constant(X, has_constant="add").astype(float)
    y = df["default"].astype(float)

    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )

    slope_names = ["pct_nonwhite_x_era_pre", "pct_nonwhite_x_era_y1516", "pct_nonwhite_x_era_y1718"]
    rows = []
    for name in slope_names:
        rows.append(
            {
                "era_slope": name,
                "coef": result.params[name],
                "se": result.bse[name],
                "p_value": result.pvalues[name],
            }
        )
        print(
            f"  [{name}] coef={result.params[name]:.4f} se={result.bse[name]:.4f} "
            f"p={result.pvalues[name]:.4g}"
        )

    # Wald tests on pairwise contrasts and joint equality
    contrasts = {
        "pre_vs_era1516": "pct_nonwhite_x_era_pre - pct_nonwhite_x_era_y1516 = 0",
        "era1516_vs_era1718": "pct_nonwhite_x_era_y1516 - pct_nonwhite_x_era_y1718 = 0",
        "pre_vs_era1718": "pct_nonwhite_x_era_pre - pct_nonwhite_x_era_y1718 = 0",
    }
    joint = "(pct_nonwhite_x_era_pre = pct_nonwhite_x_era_y1516), (pct_nonwhite_x_era_y1516 = pct_nonwhite_x_era_y1718)"

    print("\n--- pairwise contrasts (Wald) ---")
    for label, hyp in contrasts.items():
        t = result.t_test(hyp)
        diff = float(np.ravel(t.effect)[0])
        se = float(np.ravel(t.sd)[0])
        tval = float(np.ravel(t.tvalue)[0])
        pval = float(np.ravel(t.pvalue)[0])
        print(f"  [{label}] diff={diff:.4f} se={se:.4f} t={tval:.3f} p={pval:.4g}")
        rows.append({"era_slope": f"contrast_{label}", "coef": diff, "se": se, "p_value": pval})

    print("\n--- joint test: all three era slopes equal ---")
    wald = result.wald_test(joint, scalar=True)
    print(
        f"  statistic={wald.statistic:.4f} df={wald.df_denom if hasattr(wald, 'df_denom') else '2'} "
        f"p={wald.pvalue:.4g}"
    )
    rows.append(
        {
            "era_slope": "joint_all_equal",
            "coef": float(wald.statistic),
            "se": None,
            "p_value": float(wald.pvalue),
        }
    )

    pd.DataFrame(rows).to_csv(OUT / "era_interaction_test.csv", index=False)


if __name__ == "__main__":
    main()

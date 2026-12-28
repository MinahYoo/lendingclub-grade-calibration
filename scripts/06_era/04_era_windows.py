"""2012~2014, 2015~2016, 2017~2018년의 H2 계수와 표본 구성."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]
RACE_SIMPLE = ["pct_nonwhite"]


def build_design(df, race_vars, grade_col="sub_grade"):
    X = df[FIN_VARS + race_vars].copy()
    grade_dummies = pd.get_dummies(df[grade_col], prefix=grade_col, drop_first=True)
    year_dummies = pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True)
    state_dummies = pd.get_dummies(df["state"], prefix="state", drop_first=True)
    X = pd.concat([X, grade_dummies, year_dummies, state_dummies], axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df, race_vars=RACE_SIMPLE, grade_col="sub_grade"):
    X = build_design(df, race_vars, grade_col)
    y = df["default"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    coef = result.params["pct_nonwhite"]
    se = result.bse["pct_nonwhite"]
    p = result.pvalues["pct_nonwhite"]
    return coef, se, p


def main():
    cols = [
        "default",
        "grade",
        "sub_grade",
        "amount",
        "app_year",
        "state",
        "zip3",
        "pct_nonwhite",
        "credit_score_proxy",
    ] + FIN_VARS
    cols = list(dict.fromkeys(cols))
    df = pd.read_parquet(PROCESSED_DIR / "accepted_outcome.parquet", columns=cols)
    required = FIN_VARS + RACE_SIMPLE + ["state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    print(f"[dropna] {before:,} -> {len(df):,} rows")

    windows = {
        "pre 2012-2014": df[(df["app_year"] >= 2012) & (df["app_year"] <= 2014)],
        "post 2015+ (all)": df[df["app_year"] >= 2015],
        "post 2015-2016": df[(df["app_year"] >= 2015) & (df["app_year"] <= 2016)],
        "post 2017-2018": df[df["app_year"] >= 2017],
    }

    reg_rows = []
    for label, g in windows.items():
        if len(g) < 5000:
            print(f"  [skip] {label}: n={len(g):,} too small")
            continue
        coef, se, p = fit(g)
        reg_rows.append(
            {"window": label, "n": len(g), "coef_pct_nonwhite": coef, "se": se, "p_value": p}
        )
        print(f"  [{label}] n={len(g):,} coef={coef:.4f} se={se:.4f} p={p:.4g}")
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUT / "tables" / "era_gap_regression_windows.csv", index=False)

    pre_rows = reg_df.loc[reg_df["window"].str.startswith("pre"), "coef_pct_nonwhite"]
    post_rows = reg_df.loc[reg_df["window"] == "post 2015+ (all)", "coef_pct_nonwhite"]
    if pre_rows.empty or post_rows.empty:
        raise SystemExit(
            "[error] pre(2012-2014) or post(2015+) window was skipped for having "
            "n<5000 -- the era-gap ratio needs both windows fit; check upstream "
            "sample size before rerunning"
        )
    pre_coef = pre_rows.values[0]
    post_coef = post_rows.values[0]
    ratio = post_coef / pre_coef
    print(
        f"\n[gap] pre(2012-2014)={pre_coef:.4f} vs post(2015+)={post_coef:.4f} -> ratio={ratio:.2f}x"
    )

    # sample composition comparison
    print("\n--- sample composition: pre(2012-2014) vs post(2015+) ---")
    comp_rows = []
    for label, g in [
        ("pre 2012-2014", windows["pre 2012-2014"]),
        ("post 2015+", windows["post 2015+ (all)"]),
    ]:
        grade_dist = g["grade"].value_counts(normalize=True).sort_index()
        comp_rows.append(
            {
                "window": label,
                "n": len(g),
                "mean_loan_amount": g["amount"].mean(),
                "mean_pct_nonwhite": g["pct_nonwhite"].mean(),
                "sd_pct_nonwhite": g["pct_nonwhite"].std(),
                "n_distinct_zip3": g["zip3"].nunique(),
                "mean_credit_score_proxy": g["credit_score_proxy"].mean(),
                "default_rate": g["default"].mean(),
                **{f"grade_{gr}_share": grade_dist.get(gr, 0.0) for gr in "ABCDEFG"},
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "tables" / "era_gap_sample_composition.csv", index=False)
    print(comp_df.to_string(index=False))

    # plot: grade share pre vs post
    fig, ax = plt.subplots(figsize=(7, 4.5))
    grades = list("ABCDEFG")
    x = range(len(grades))
    pre_shares = [comp_df.loc[0, f"grade_{g}_share"] for g in grades]
    post_shares = [comp_df.loc[1, f"grade_{g}_share"] for g in grades]
    width = 0.35
    ax.bar([i - width / 2 for i in x], pre_shares, width, label="pre 2012-2014")
    ax.bar([i + width / 2 for i in x], post_shares, width, label="post 2015+")
    ax.set_xticks(list(x))
    ax.set_xticklabels(grades)
    ax.set_ylabel("Share of sample")
    ax.set_title("Grade distribution: pre(2012-2014) vs post(2015+)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "era_gap_composition.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

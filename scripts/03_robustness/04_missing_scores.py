"""신용점수 결측을 처리하는 세 방식에 따른 H1 계수."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 800_000


def build_design(df, fin_vars, extra=()):
    X = df[fin_vars + ["pct_nonwhite"]].copy()
    parts = [X]
    parts.append(pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True))
    parts.append(pd.get_dummies(df["state"], prefix="state", drop_first=True))
    for e in extra:
        parts.append(df[[e]])
    X = pd.concat(parts, axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit_logit(df, fin_vars, extra=(), label=""):
    X = build_design(df, fin_vars, extra)
    y = df["approved"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    coef, se, p = (
        result.params["pct_nonwhite"],
        result.bse["pct_nonwhite"],
        result.pvalues["pct_nonwhite"],
    )
    print(f"  [{label}] n={len(df):,} pct_nonwhite coef={coef:.4f} se={se:.4f} p={p:.4g}")
    return coef, se, p


def build_unrestricted_combined():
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

    race_panel = pd.read_parquet(PROCESSED_DIR / "zip3_race_panel.parquet")
    race_panel["zip3"] = race_panel["zip3"].astype(str).str.zfill(3)

    acc = pd.read_parquet(PROCESSED_DIR / "accepted_raw.parquet")
    acc["vintage"] = acc["issue_year"].clip(lower=2012, upper=2018)
    acc = acc.merge(race_panel, on=["zip3", "vintage"], how="left")
    acc = acc[acc["pct_nonwhite"].notna()]
    acc["approved"] = 1
    acc["amount"] = acc["loan_amnt"]
    acc["credit_score_proxy"] = (acc["fico_range_low"] + acc["fico_range_high"]) / 2
    acc["emp_length_years"] = acc["emp_length"].apply(parse_emp_length)
    acc["app_year"] = acc["issue_year"]
    acc["state"] = acc["addr_state"]

    rej = pd.read_parquet(PROCESSED_DIR / "rejected_raw.parquet")
    rej["vintage"] = rej["application_year"].clip(lower=2012, upper=2018)
    rej = rej.merge(race_panel, on=["zip3", "vintage"], how="left")
    rej = rej[rej["pct_nonwhite"].notna()]
    rej["approved"] = 0
    rej["amount"] = rej["amount_requested"]
    rej["credit_score_proxy"] = rej["risk_score"]  # NOT dropped if missing here
    rej["emp_length_years"] = rej["emp_length"].apply(parse_emp_length)
    rej["app_year"] = rej["application_year"]

    cols = [
        "approved",
        "amount",
        "credit_score_proxy",
        "dti",
        "emp_length_years",
        "pct_nonwhite",
        "state",
        "app_year",
    ]
    combined = pd.concat([acc[cols], rej[cols]], ignore_index=True)
    print(
        f"[rebuild] unrestricted combined sample (credit_score_proxy NOT "
        f"dropna'd at source): {len(combined):,} rows, "
        f"{combined['credit_score_proxy'].isna().mean():.1%} missing credit_score_proxy"
    )
    return combined


def main():

    combined = build_unrestricted_combined()
    fin_vars_full = ["amount", "credit_score_proxy", "dti"]
    fin_vars_excl = ["amount", "dti"]

    rows = []

    req = fin_vars_full + ["pct_nonwhite", "state", "app_year"]
    df_a = combined.dropna(subset=req)
    if len(df_a) > SUBSAMPLE_N:
        df_a = df_a.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
    coef, se, p = fit_logit(df_a, fin_vars_full, label="(a) complete-case")
    rows.append(
        {
            "spec": "(a) complete-case",
            "n": len(df_a),
            "coef_pct_nonwhite": coef,
            "std_err": se,
            "p_value": p,
        }
    )

    req_b = fin_vars_excl + ["pct_nonwhite", "state", "app_year"]
    df_b = combined.dropna(subset=req_b)
    if len(df_b) > SUBSAMPLE_N:
        df_b = df_b.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
    coef, se, p = fit_logit(
        df_b, fin_vars_excl, label="(b) exclude credit_score_proxy, keep all rows"
    )
    rows.append(
        {
            "spec": "(b) exclude credit_score_proxy, keep all rows",
            "n": len(df_b),
            "coef_pct_nonwhite": coef,
            "std_err": se,
            "p_value": p,
        }
    )

    # (c) missing-indicator: impute + dummy, keep all rows
    req_c = fin_vars_excl + ["pct_nonwhite", "state", "app_year"]
    df_c = combined.dropna(subset=req_c).copy()
    df_c["credit_score_missing"] = df_c["credit_score_proxy"].isna().astype(float)
    mean_score = df_c["credit_score_proxy"].mean()
    df_c["credit_score_proxy"] = df_c["credit_score_proxy"].fillna(mean_score)
    if len(df_c) > SUBSAMPLE_N:
        df_c = df_c.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)
    coef, se, p = fit_logit(
        df_c,
        fin_vars_full,
        extra=["credit_score_missing"],
        label="(c) missing-indicator, keep all rows",
    )
    rows.append(
        {
            "spec": "(c) missing-indicator, keep all rows",
            "n": len(df_c),
            "coef_pct_nonwhite": coef,
            "std_err": se,
            "p_value": p,
        }
    )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rq1_missingness_spec_comparison.csv", index=False)
    print("\n--- comparison ---")
    print(out.to_string(index=False))

    # does missingness itself correlate with zip3 race composition?
    rejected_only = (
        combined[combined["approved"] == 0]
        .dropna(subset=["pct_nonwhite", "state", "app_year"])
        .copy()
    )
    rejected_only["missing"] = rejected_only["credit_score_proxy"].isna().astype(float)
    if len(rejected_only) > SUBSAMPLE_N:
        rejected_only = rejected_only.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE)

    X = rejected_only[["pct_nonwhite"]].copy()
    X = pd.concat(
        [
            X,
            pd.get_dummies(rejected_only["app_year"].astype(int), prefix="year", drop_first=True),
            pd.get_dummies(rejected_only["state"], prefix="state", drop_first=True),
        ],
        axis=1,
    )
    X = sm.add_constant(X, has_constant="add").astype(float)
    y = rejected_only["missing"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": rejected_only["state"].values}
    )
    coef, se, p = (
        result.params["pct_nonwhite"],
        result.bse["pct_nonwhite"],
        result.pvalues["pct_nonwhite"],
    )
    print(
        f"  n={len(rejected_only):,} missing_rate={y.mean():.1%} "
        f"pct_nonwhite coef={coef:.4f} se={se:.4f} p={p:.4g}"
    )
    pd.DataFrame(
        [
            {
                "n": len(rejected_only),
                "missing_rate": y.mean(),
                "coef_pct_nonwhite": coef,
                "std_err": se,
                "p_value": p,
            }
        ]
    ).to_csv(OUT / "rq1_missingness_vs_race.csv", index=False)


if __name__ == "__main__":
    main()

"""승인 대출의 FICO와 거절 신청의 Risk Score 분포 비교."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "tables").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N_LOGIT = 800_000
FIN_VARS = ["amount", "credit_score_proxy", "dti", "emp_length_years"]
RACE_SIMPLE = ["pct_nonwhite"]
RACE_DETAIL = ["pct_black", "pct_asian", "pct_native", "pct_hispanic"]


def describe(series, label):
    s = series.dropna()
    return {
        "source": label,
        "n": len(s),
        "n_missing": series.isna().sum(),
        "min": s.min(),
        "max": s.max(),
        "mean": s.mean(),
        "median": s.median(),
        "std": s.std(),
    }


def build_design(df, race_vars, score_col="credit_score_proxy"):
    fin = ["amount", score_col, "dti", "emp_length_years"]
    X = df[fin + race_vars].copy()
    year_dummies = pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True)
    state_dummies = pd.get_dummies(df["state"], prefix="state", drop_first=True)
    X = pd.concat([X, year_dummies, state_dummies], axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit_logit(df, race_vars, score_col, label):
    X = build_design(df, race_vars, score_col)
    y = df["approved"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    fin = ["amount", score_col, "dti", "emp_length_years"]
    out = pd.DataFrame(
        {
            "coef": result.params,
            "std_err": result.bse,
            "z": result.tvalues,
            "p_value": result.pvalues,
        }
    ).loc[fin + race_vars + ["const"]]
    out.to_csv(OUT / "tables" / f"{label}.csv")
    print(f"\n[{label}] n={len(df):,}")
    print(out.to_string())
    return out


def main():

    # raw underlying values, before the two sources get stacked
    accepted_raw = pd.read_parquet(
        PROCESSED_DIR / "accepted_raw.parquet", columns=["fico_range_low", "fico_range_high"]
    )
    fico_avg = (accepted_raw["fico_range_low"] + accepted_raw["fico_range_high"]) / 2

    rejected_raw = pd.read_parquet(PROCESSED_DIR / "rejected_raw.parquet", columns=["risk_score"])
    risk_score = rejected_raw["risk_score"]

    stats = pd.DataFrame(
        [
            describe(fico_avg, "accepted: fico_avg"),
            describe(risk_score, "rejected: risk_score (raw, before dropna merge)"),
        ]
    )
    stats.to_csv(OUT / "tables" / "credit_score_scale_stats.csv", index=False)
    print(stats.to_string(index=False))

    combined = pd.read_parquet(
        PROCESSED_DIR / "approval_combined.parquet",
        columns=[
            "approved",
            "credit_score_proxy",
            "amount",
            "dti",
            "emp_length_years",
            "pct_nonwhite",
            "pct_black",
            "pct_asian",
            "pct_native",
            "pct_hispanic",
            "state",
            "app_year",
        ],
    )
    stats_used = pd.DataFrame(
        [
            describe(
                combined.loc[combined["approved"] == 1, "credit_score_proxy"],
                "approval_combined, approved==1 (accepted, fico_avg)",
            ),
            describe(
                combined.loc[combined["approved"] == 0, "credit_score_proxy"],
                "approval_combined, approved==0 (rejected, risk_score)",
            ),
        ]
    )
    stats_used.to_csv(OUT / "tables" / "credit_score_scale_stats_as_used.csv", index=False)
    print("\n--- as actually used in approval_combined (post merge/dropna) ---")
    print(stats_used.to_string(index=False))

    # histogram, raw values
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(fico_avg.dropna(), bins=60, color="#4472C4", alpha=0.85)
    axes[0].set_title("Accepted: fico_avg\n(mean(fico_range_low, fico_range_high))")
    axes[0].set_xlabel("Score")
    axes[0].set_ylabel("Count")
    axes[1].hist(risk_score.dropna(), bins=60, color="#C00000", alpha=0.85)
    axes[1].set_title("Rejected: risk_score\n(raw Risk_Score column)")
    axes[1].set_xlabel("Score")
    plt.suptitle("credit_score_proxy source-scale comparison (raw, pre-merge)")
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "credit_score_scale_check.png", dpi=300)
    plt.close()

    # overlap check
    fico_range = (fico_avg.min(), fico_avg.max())
    risk_range = (risk_score.min(), risk_score.max())
    overlap_lo = max(fico_range[0], risk_range[0])
    overlap_hi = min(fico_range[1], risk_range[1])
    print(f"\nfico_avg range: {fico_range}")
    print(f"risk_score range: {risk_range}")
    if overlap_hi > overlap_lo:
        print(f"[overlap] ranges overlap: [{overlap_lo:.1f}, {overlap_hi:.1f}]")
    else:
        print("[no overlap] the two score ranges DO NOT overlap at all")

    required = FIN_VARS + RACE_DETAIL + ["pct_nonwhite", "state", "app_year"]
    df = combined.dropna(subset=required)
    logit_df = df.sample(n=min(SUBSAMPLE_N_LOGIT, len(df)), random_state=RANDOM_STATE).copy()
    print(f"\n[subsample] n={len(logit_df):,} (matches RQ1's logit sample)")

    mu, sigma = logit_df["credit_score_proxy"].mean(), logit_df["credit_score_proxy"].std()
    logit_df["credit_score_proxy_z"] = (logit_df["credit_score_proxy"] - mu) / sigma
    print(f"[zscore] credit_score_proxy: mean={mu:.2f}, std={sigma:.2f} (over the 800K subsample)")

    fit_logit(logit_df, RACE_SIMPLE, "credit_score_proxy_z", "stage1_rq1_simple_zscore_coefs")
    fit_logit(logit_df, RACE_DETAIL, "credit_score_proxy_z", "stage1_rq1_detail_zscore_coefs")


if __name__ == "__main__":
    main()

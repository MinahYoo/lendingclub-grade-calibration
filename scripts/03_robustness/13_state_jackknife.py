"""주를 하나씩 뺀 잭나이프 표준오차 (30만 건 표본)."""

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 300_000
FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]
PARTIAL_CSV = OUT / "rq2_state_jackknife_se.csv"


def build_design(df):
    X = df[FIN_VARS + ["pct_nonwhite"]].copy()
    X = pd.concat(
        [
            X,
            pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
            pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
            pd.get_dummies(df["state"], prefix="state", drop_first=True),
        ],
        axis=1,
    )
    return sm.add_constant(X, has_constant="add").astype(float)


def fit(df):
    X = build_design(df)
    y = df["default"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    coef = float(result.params["pct_nonwhite"])
    se = float(result.bse["pct_nonwhite"])
    p = float(result.pvalues["pct_nonwhite"])
    del X, y, result
    gc.collect()
    return coef, se, p


def main():
    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required)
    df = df.sample(n=SUBSAMPLE_N, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"[subsample] {before:,} -> {len(df):,} rows (seed={RANDOM_STATE})", flush=True)

    full_coef, full_se_cr0, full_p = fit(df)
    states = sorted(df["state"].unique())
    G = len(states)
    print(
        f"[full fit] coef={full_coef:.4f} CR0-SE={full_se_cr0:.4f} p={full_p:.4g} (G={G} states)",
        flush=True,
    )

    pd.DataFrame([{"state_dropped": "FULL_SAMPLE", "coef_pct_nonwhite": full_coef}]).to_csv(
        PARTIAL_CSV, index=False
    )

    state_counts = df["state"].value_counts()
    jack_coefs = []
    for i, s in enumerate(states):
        mask = df["state"] != s
        df_sub = df.loc[mask]
        c, _, _ = fit(df_sub)
        jack_coefs.append(c)
        print(
            f"  [{i + 1}/{G}] drop state={s} (n_dropped={int(state_counts[s])}) -> coef={c:.4f}",
            flush=True,
        )
        pd.DataFrame([{"state_dropped": s, "coef_pct_nonwhite": c}]).to_csv(
            PARTIAL_CSV, mode="a", header=False, index=False
        )
        del df_sub, mask
        gc.collect()

    jack_coefs = np.array(jack_coefs)
    beta_dot = jack_coefs.mean()
    jack_var = ((G - 1) / G) * np.sum((jack_coefs - beta_dot) ** 2)
    jack_se = float(np.sqrt(jack_var))
    t_stat = full_coef / jack_se
    p_jack = float(2 * (1 - stats.t.cdf(abs(t_stat), df=G - 1)))

    print(
        f"\n[jackknife] SE={jack_se:.4f} (vs CR0-SE={full_se_cr0:.4f}), "
        f"t({G - 1})={t_stat:.3f}, p={p_jack:.4g}",
        flush=True,
    )

    summary = pd.DataFrame(
        [
            {
                "n": len(df),
                "G_clusters": G,
                "full_coef": full_coef,
                "cr0_cluster_se": full_se_cr0,
                "cr0_p_value": full_p,
                "jackknife_se": jack_se,
                "jackknife_t_stat": t_stat,
                "jackknife_p_value_tG1": p_jack,
            }
        ]
    )
    summary.to_csv(OUT / "rq2_state_jackknife_summary.csv", index=False)


if __name__ == "__main__":
    main()

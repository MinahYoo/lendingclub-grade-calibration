"""소수인종 비율 5분위별 평균 조정 예측확률과 델타법 신뢰구간."""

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
QUINTILE_LABELS = ["Q1", "Q2", "Q3", "Q4", "Q5"]


def base_parts(df):
    return [
        pd.get_dummies(df["sub_grade"], prefix="sub_grade", drop_first=True),
        pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True),
        pd.get_dummies(df["state"], prefix="state", drop_first=True),
    ]


def main():
    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "sub_grade", "app_year", "state", "pct_nonwhite"] + FIN_VARS,
    )
    required = FIN_VARS + ["pct_nonwhite", "state", "app_year", "sub_grade", "default"]
    before = len(df)
    df = df.dropna(subset=required).reset_index(drop=True)
    print(f"[dropna] {before:,} -> {len(df):,} rows")
    y = df["default"].astype(float)

    quintiles = pd.qcut(df["pct_nonwhite"], 5, labels=QUINTILE_LABELS)
    q_dummies = pd.get_dummies(quintiles, prefix="q", drop_first=True)  # Q2..Q5 vs Q1
    list(q_dummies.columns)

    base = base_parts(df)
    X = pd.concat([df[FIN_VARS + ["pct_nonwhite"]], q_dummies] + base, axis=1)
    X = sm.add_constant(X, has_constant="add").astype(float)
    columns = list(X.columns)

    print(f"[fit] n={len(df):,}, k={X.shape[1]} columns, cluster=state")
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    beta = result.params[columns].values
    cov = result.cov_params().loc[columns, columns].values

    quintile_means = df.groupby(quintiles, observed=True)["pct_nonwhite"].mean()
    print("\n[quintile mean pct_nonwhite]")
    print(quintile_means)

    rows = []
    Xmat = X.values
    idx_pnw = columns.index("pct_nonwhite")
    q_idx = {q: columns.index(f"q_{q}") for q in QUINTILE_LABELS if f"q_{q}" in columns}

    for q in QUINTILE_LABELS:
        Xq = Xmat.copy()
        Xq[:, idx_pnw] = quintile_means[q]
        for other_q, idx in q_idx.items():
            Xq[:, idx] = 1.0 if other_q == q else 0.0
        eta = Xq @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        aap = float(p.mean())
        w = p * (1.0 - p)
        grad = (Xq * w[:, None]).mean(axis=0)
        var_aap = float(grad @ cov @ grad)
        se_aap = float(np.sqrt(var_aap))
        ci_lo, ci_hi = aap - 1.96 * se_aap, aap + 1.96 * se_aap
        rows.append(
            {
                "quintile": q,
                "mean_pct_nonwhite": float(quintile_means[q]),
                "n": int((quintiles == q).sum()),
                "adjusted_predicted_probability": aap,
                "se": se_aap,
                "ci_lower_95": ci_lo,
                "ci_upper_95": ci_hi,
            }
        )
        print(
            f"  [{q}] mean_pct_nonwhite={quintile_means[q]:.4f} AAP={aap:.5f} "
            f"(SE={se_aap:.5f}, 95% CI [{ci_lo:.5f}, {ci_hi:.5f}])"
        )

    out_df = pd.DataFrame(rows)

    # pairwise contrasts of interest: adjacent quintiles + Q5 vs Q1
    print("\n--- pairwise contrasts (delta method) ---")
    contrast_rows = []
    pairs = [("Q2", "Q1"), ("Q3", "Q2"), ("Q4", "Q3"), ("Q5", "Q4"), ("Q5", "Q1")]
    grads = {}
    aaps = {}
    for q in QUINTILE_LABELS:
        Xq = Xmat.copy()
        Xq[:, idx_pnw] = quintile_means[q]
        for other_q, idx in q_idx.items():
            Xq[:, idx] = 1.0 if other_q == q else 0.0
        eta = Xq @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        aaps[q] = float(p.mean())
        w = p * (1.0 - p)
        grads[q] = (Xq * w[:, None]).mean(axis=0)

    for hi, lo in pairs:
        diff = aaps[hi] - aaps[lo]
        grad_diff = grads[hi] - grads[lo]
        var_diff = float(grad_diff @ cov @ grad_diff)
        se_diff = float(np.sqrt(var_diff))
        z = diff / se_diff
        from scipy import stats

        p_val = float(2 * (1 - stats.norm.cdf(abs(z))))
        contrast_rows.append(
            {"contrast": f"{hi}-{lo}", "diff": diff, "se": se_diff, "z": z, "p_value": p_val}
        )
        print(f"  [{hi}-{lo}] diff={diff:.5f} se={se_diff:.5f} z={z:.3f} p={p_val:.4g}")

    contrast_df = pd.DataFrame(contrast_rows)
    out_df.to_csv(OUT / "quintile_adjusted_predicted_probabilities.csv", index=False)
    contrast_df.to_csv(OUT / "quintile_aap_contrasts.csv", index=False)


if __name__ == "__main__":
    main()

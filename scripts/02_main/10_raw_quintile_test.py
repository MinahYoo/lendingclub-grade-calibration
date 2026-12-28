"""재무변수를 통제하지 않은 5분위 차이의 검정."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "grade", "state", "pct_nonwhite"],
    )
    required = ["default", "grade", "state", "pct_nonwhite"]
    before = len(df)
    df = df.dropna(subset=required).reset_index(drop=True)
    print(
        f"[dropna] {before:,} -> {len(df):,} rows (calibration-style sample: "
        f"default/grade/pct_nonwhite only, matching §3.2's O/E table population)"
    )

    quintiles = pd.qcut(df["pct_nonwhite"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    q_dummies = pd.get_dummies(quintiles, prefix="q", drop_first=True)  # Q2..Q5 vs Q1
    q_terms = list(q_dummies.columns)

    X = pd.concat([q_dummies, pd.get_dummies(df["grade"], prefix="grade", drop_first=True)], axis=1)
    X = sm.add_constant(X, has_constant="add").astype(float)
    y = df["default"].astype(float)

    print(
        f"[fit] n={len(df):,}, k={X.shape[1]} columns (grade FE + quintile indicators, "
        f"NO financial-variable controls -- matches raw O/E)"
    )
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )

    R = pd.DataFrame(0.0, index=q_terms, columns=X.columns)
    for t in q_terms:
        R.loc[t, t] = 1.0
    wald = result.wald_test(R.values, scalar=True)
    print("\n[joint test] H0: quintile indicators (Q2-Q5 vs Q1) jointly zero, grade FE only")
    print(f"  Wald stat={float(wald.statistic):.3f}, df={len(q_terms)}, p={float(wald.pvalue):.4g}")

    rows = [
        {
            "test": "raw O/E: quintile indicators jointly zero (grade FE, no financial controls)",
            "wald_statistic": float(wald.statistic),
            "df": len(q_terms),
            "p_value": float(wald.pvalue),
        }
    ]
    for t in q_terms:
        rows.append(
            {
                "test": f"{t} vs Q1 (raw, grade FE only)",
                "coef": result.params[t],
                "se": result.bse[t],
                "p_value": result.pvalues[t],
            }
        )
        print(
            f"  [{t} vs Q1] coef={result.params[t]:.4f} se={result.bse[t]:.4f} "
            f"p={result.pvalues[t]:.4g}"
        )

    # direct Q5 vs Q1 contrast (already = q_Q5 coefficient since Q1 is reference)
    q5_coef = result.params["q_Q5"]
    q5_p = result.pvalues["q_Q5"]
    print(
        f"\n[Q5 vs Q1 contrast] coef={q5_coef:.4f}, p={q5_p:.4g} "
        f"(this IS the formal test the raw O/E table lacked)"
    )

    pd.DataFrame(rows).to_csv(OUT / "raw_oe_formal_test.csv", index=False)


if __name__ == "__main__":
    main()

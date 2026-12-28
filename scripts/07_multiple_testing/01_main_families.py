"""기본 가설, 인종별, 등급·지역별, 비선형성 검정의 Holm·BH 보정 (F1~F4)."""

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES = PROJECT_ROOT / "output" / "tables"
V2TABLES = PROJECT_ROOT / "output" / "tables"
OUT = V2TABLES
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05


def main():
    rows = []

    # F1: primary hypotheses
    rq1_simple = pd.read_csv(TABLES / "stage1_rq1_simple_coefs.csv", index_col=0)
    rq2_simple = pd.read_csv(TABLES / "stage2_rq2_subgrade_simple_coefs.csv", index_col=0)
    rows.append(
        {
            "family": "F1_primary",
            "test": "RQ1 approval ~ pct_nonwhite",
            "p_value": rq1_simple.loc["pct_nonwhite", "p_value"],
        }
    )
    rows.append(
        {
            "family": "F1_primary",
            "test": "RQ2 default ~ pct_nonwhite (sub_grade FE)",
            "p_value": rq2_simple.loc["pct_nonwhite", "p_value"],
        }
    )

    # F2: secondary race-specific detail
    rq1_detail = pd.read_csv(TABLES / "stage1_rq1_detail_coefs.csv", index_col=0)
    rq2_detail = pd.read_csv(TABLES / "stage2_rq2_subgrade_detail_coefs.csv", index_col=0)
    for var in ["pct_black", "pct_asian", "pct_native", "pct_hispanic"]:
        rows.append(
            {
                "family": "F2_secondary_race",
                "test": f"RQ1_{var}",
                "p_value": rq1_detail.loc[var, "p_value"],
            }
        )
        rows.append(
            {
                "family": "F2_secondary_race",
                "test": f"RQ2_{var}",
                "p_value": rq2_detail.loc[var, "p_value"],
            }
        )

    # F3: heterogeneity
    by_grade = pd.read_csv(TABLES / "stage2_by_grade_coefs.csv")
    for _, r in by_grade.iterrows():
        rows.append(
            {"family": "F3_heterogeneity", "test": f"grade_{r['grade']}", "p_value": r["p_value"]}
        )
    by_region = pd.read_csv(TABLES / "stage5_rq5_by_region.csv")
    for _, r in by_region.iterrows():
        rows.append(
            {"family": "F3_heterogeneity", "test": f"region_{r['region']}", "p_value": r["p_value"]}
        )
    by_tercile = pd.read_csv(TABLES / "stage5_rq5_by_minority_tercile.csv")
    for _, r in by_tercile.iterrows():
        rows.append(
            {
                "family": "F3_heterogeneity",
                "test": f"tercile_{r['mshare_tercile']}",
                "p_value": r["p_value"],
            }
        )

    # F4: exploratory nonlinear (post-hoc)
    quint = pd.read_csv(V2TABLES / "ecological_fallacy_quintile_breakdown.csv")
    for _, r in quint.iterrows():
        rows.append(
            {
                "family": "F4_exploratory_nonlinear",
                "test": f"quintile_{r['quintile']}",
                "p_value": r["p_value"],
            }
        )
    quad = pd.read_csv(V2TABLES / "ecological_fallacy_quadratic_spec.csv")
    for _, r in quad.iterrows():
        rows.append(
            {
                "family": "F4_exploratory_nonlinear",
                "test": f"quadratic_{r['term']}",
                "p_value": r["p_value"],
            }
        )

    df = pd.DataFrame(rows)
    print(f"\nFamily sizes: {df['family'].value_counts().to_dict()}")

    out_rows = []
    for family, g in df.groupby("family"):
        reject_holm, p_holm, _, _ = multipletests(g["p_value"].values, alpha=ALPHA, method="holm")
        reject_bh, p_bh, _, _ = multipletests(g["p_value"].values, alpha=ALPHA, method="fdr_bh")
        g = g.copy()
        g["p_holm"] = p_holm
        g["sig_holm"] = reject_holm
        g["p_bh"] = p_bh
        g["sig_bh"] = reject_bh
        g["sig_raw"] = g["p_value"] < ALPHA
        out_rows.append(g)
        n_flip_holm = (g["sig_raw"] & ~g["sig_holm"]).sum()
        n_flip_bh = (g["sig_raw"] & ~g["sig_bh"]).sum()
        print(
            f"\n[{family}] n={len(g)}, raw-sig={g['sig_raw'].sum()}, "
            f"Holm-sig={g['sig_holm'].sum()} ({n_flip_holm} flips), "
            f"BH-sig={g['sig_bh'].sum()} ({n_flip_bh} flips)"
        )

    out = pd.concat(out_rows, ignore_index=True).sort_values(["family", "p_value"])
    out.to_csv(OUT / "multiple_testing_by_family.csv", index=False)


if __name__ == "__main__":
    main()

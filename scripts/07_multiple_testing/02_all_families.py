"""threshold 모형(F5)과 시기별 추정(F6)을 더한 전체 보정 (논문 표 9)."""

from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2TABLES = PROJECT_ROOT / "output" / "tables"
V3TABLES = PROJECT_ROOT / "output" / "tables"
OUT = V3TABLES
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
N_BOOTSTRAP_OVERID = 2000  # for flooring a nominal-zero bootstrap p-value


def main():

    existing = pd.read_csv(V2TABLES / "multiple_testing_by_family.csv")
    existing = existing[["family", "test", "p_value"]]
    print(
        f"[loaded] {len(existing)} existing tests across families: "
        f"{existing['family'].value_counts().to_dict()}"
    )

    new_rows = []

    # F5: threshold-model bundle
    baseline = pd.read_csv(V2TABLES / "simoiu_threshold_test_bootstrap_contrasts.csv")
    p_baseline = baseline.loc[
        baseline["contrast"] == "t_high - t_low", "boot_p_twosided_equiv"
    ].values[0]
    new_rows.append(
        {"family": "F5_threshold_model_bundle", "test": "pooled_baseline", "p_value": p_baseline}
    )

    meta = pd.read_csv(V3TABLES / "threshold_meta_analysis.csv")
    p_year = meta.loc[meta["label"] == "by_year", "meta_p_twosided"].values[0]
    p_region = meta.loc[meta["label"] == "by_region", "meta_p_twosided"].values[0]
    new_rows.append(
        {"family": "F5_threshold_model_bundle", "test": "by_year_meta", "p_value": p_year}
    )
    new_rows.append(
        {"family": "F5_threshold_model_bundle", "test": "by_region_meta", "p_value": p_region}
    )

    overid = pd.read_csv(V3TABLES / "threshold_lambda_ses_overid_bootstrap.csv")
    p_overid = overid["overid_test_p_value"].values[0]
    if p_overid <= 0:
        p_overid = 1.0 / (N_BOOTSTRAP_OVERID + 1)
    new_rows.append(
        {
            "family": "F5_threshold_model_bundle",
            "test": "shared_threshold_overid",
            "p_value": p_overid,
        }
    )

    # F6: era-window bundle
    era = pd.read_csv(V3TABLES / "era_gap_regression_windows.csv")
    for _, r in era.iterrows():
        new_rows.append(
            {"family": "F6_era_window_bundle", "test": f"{r['window']}", "p_value": r["p_value"]}
        )

    narrow = pd.read_csv(V3TABLES / "narrow_window_regression.csv")
    narrow = narrow[narrow["window"] != "full calendar year 2014"]
    for _, r in narrow.iterrows():
        new_rows.append(
            {"family": "F6_era_window_bundle", "test": f"{r['window']}", "p_value": r["p_value"]}
        )

    new_df = pd.DataFrame(new_rows)
    print(
        f"\n[new] {len(new_df)} new tests across F5/F6: {new_df['family'].value_counts().to_dict()}"
    )

    full = pd.concat([existing, new_df], ignore_index=True)

    out_rows = []
    for family, g in full.groupby("family"):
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
        if n_flip_holm or n_flip_bh:
            flips = g[g["sig_raw"] & (~g["sig_holm"] | ~g["sig_bh"])]
            print(flips[["test", "p_value", "p_holm", "p_bh"]].to_string(index=False))

    out = pd.concat(out_rows, ignore_index=True).sort_values(["family", "p_value"])
    out.to_csv(OUT / "multiple_testing_by_family_updated.csv", index=False)


if __name__ == "__main__":
    main()

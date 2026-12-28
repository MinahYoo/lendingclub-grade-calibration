"""threshold 모형들의 결과를 한 표로 모은다."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2 = PROJECT_ROOT / "output" / "tables"
V3 = PROJECT_ROOT / "output" / "tables"
OUT = PROJECT_ROOT / "output"


def main():

    baseline = pd.read_csv(V2 / "simoiu_threshold_test_bootstrap_contrasts.csv")
    base_row = baseline[baseline["contrast"] == "t_high - t_low"].iloc[0]

    meta = pd.read_csv(V3 / "threshold_meta_analysis.csv")
    by_year = meta[meta["label"] == "by_year"].iloc[0]
    by_region = meta[meta["label"] == "by_region"].iloc[0]

    overid = pd.read_csv(V3 / "threshold_lambda_ses_overid_bootstrap.csv").iloc[0]

    rows = [
        {
            "spec": "0. Baseline",
            "groups": "tercile (3)",
            "n_moments": 6,
            "n_params": 6,
            "overidentified": False,
            "key_result": f"t_high-t_low mean={base_row['mean']:.4f}",
            "p_value": base_row["boot_p_twosided_equiv"],
            "identification_status": "exactly identified (2 moments/2 unknowns per group, "
            "lambda fixed & shared, not estimated)",
        },
        {
            "spec": "1a. Year-stratified + meta-analysis",
            "groups": "tercile x year (up to 7 strata)",
            "n_moments": "6 per stratum (still exact per stratum)",
            "n_params": "6 per stratum",
            "overidentified": False,
            "key_result": f"meta-estimate={by_year['meta_estimate']:.5f}, I2={by_year['I2_pct']:.1f}% "
            f"(k={int(by_year['k_strata'])} strata)",
            "p_value": by_year["meta_p_twosided"],
            "identification_status": "each (tercile,year) cell still exactly identified; "
            "meta-analysis only tests temporal STABILITY of the pooled "
            "estimate, does not add overidentifying restrictions",
        },
        {
            "spec": "1b. Region-stratified + meta-analysis",
            "groups": "tercile x census region (4 strata)",
            "n_moments": "6 per stratum",
            "n_params": "6 per stratum",
            "overidentified": False,
            "key_result": f"meta-estimate={by_region['meta_estimate']:.5f}, I2={by_region['I2_pct']:.1f}% "
            f"(k={int(by_region['k_strata'])} strata)",
            "p_value": by_region["meta_p_twosided"],
            "identification_status": "same as 1a; region-level heterogeneity test only",
        },
        {
            "spec": "2. SES-driven lambda, shared threshold",
            "groups": "quintile (5)",
            "n_moments": 10,
            "n_params": 8,
            "overidentified": True,
            "key_result": f"SSE_observed={overid['sse_observed']:.2f} vs bootstrap-null "
            f"mean={overid['boot_sse_mean']:.2f} (95th pct={overid['boot_sse_p95']:.2f})",
            "p_value": overid["overid_test_p_value"],
            "identification_status": f"overidentified: {int(overid['df_overidentifying_restrictions'])} "
            "overidentifying restrictions; parametric-bootstrap goodness-of-fit test "
            "of H0 'shared threshold + SES-driven lambda explains the data'",
        },
    ]
    comp = pd.DataFrame(rows)
    comp.to_csv(V3 / "threshold_extended_comparison.csv", index=False)
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()

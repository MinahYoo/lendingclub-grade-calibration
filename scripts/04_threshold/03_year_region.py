"""연도별, 지역별 임계값 추정과 메타분석 (논문 표 5b)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import betainc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
GROUPS = ["low", "mid", "high"]
LAMBDA_FIXED = 20.0
N_BOOTSTRAP = 1500
MIN_N_APPLIED = 3000  # minimum applicants in a (tercile, stratum) cell
MIN_N_RESOLVED = 400  # minimum resolved loans in a (tercile, stratum) cell

REGION_MAP = {
    "CT": "Northeast",
    "ME": "Northeast",
    "MA": "Northeast",
    "NH": "Northeast",
    "RI": "Northeast",
    "VT": "Northeast",
    "NJ": "Northeast",
    "NY": "Northeast",
    "PA": "Northeast",
    "IL": "Midwest",
    "IN": "Midwest",
    "MI": "Midwest",
    "OH": "Midwest",
    "WI": "Midwest",
    "IA": "Midwest",
    "KS": "Midwest",
    "MN": "Midwest",
    "MO": "Midwest",
    "NE": "Midwest",
    "ND": "Midwest",
    "SD": "Midwest",
    "DE": "South",
    "FL": "South",
    "GA": "South",
    "MD": "South",
    "NC": "South",
    "SC": "South",
    "VA": "South",
    "DC": "South",
    "WV": "South",
    "AL": "South",
    "KY": "South",
    "MS": "South",
    "TN": "South",
    "AR": "South",
    "LA": "South",
    "OK": "South",
    "TX": "South",
    "AZ": "West",
    "CO": "West",
    "ID": "West",
    "MT": "West",
    "NV": "West",
    "NM": "West",
    "UT": "West",
    "WY": "West",
    "AK": "West",
    "CA": "West",
    "HI": "West",
    "OR": "West",
    "WA": "West",
}


def build_unrestricted_applicant_population():
    race_panel = pd.read_parquet(PROCESSED_DIR / "zip3_race_panel.parquet")
    race_panel["zip3"] = race_panel["zip3"].astype(str).str.zfill(3)

    acc = pd.read_parquet(
        PROCESSED_DIR / "accepted_raw.parquet", columns=["zip3", "issue_year", "addr_state"]
    )
    acc = acc.rename(columns={"addr_state": "state", "issue_year": "year"})
    acc["vintage"] = acc["year"].clip(lower=2012, upper=2018)
    acc = acc.merge(
        race_panel[["zip3", "vintage", "pct_nonwhite"]], on=["zip3", "vintage"], how="left"
    )
    acc = acc[acc["pct_nonwhite"].notna()]
    acc["approved"] = 1

    rej = pd.read_parquet(
        PROCESSED_DIR / "rejected_raw.parquet", columns=["zip3", "application_year", "state"]
    )
    rej = rej.rename(columns={"application_year": "year"})
    rej["vintage"] = rej["year"].clip(lower=2012, upper=2018)
    rej = rej.merge(
        race_panel[["zip3", "vintage", "pct_nonwhite"]], on=["zip3", "vintage"], how="left"
    )
    rej = rej[rej["pct_nonwhite"].notna()]
    rej["approved"] = 0

    combined = pd.concat(
        [
            acc[["zip3", "year", "state", "pct_nonwhite", "approved"]],
            rej[["zip3", "year", "state", "pct_nonwhite", "approved"]],
        ],
        ignore_index=True,
    )
    return combined


def search_rate_fn(phi, t, lam=LAMBDA_FIXED):
    a, b = phi * lam, (1 - phi) * lam
    return 1 - betainc(a, b, t)


def hit_rate_fn(phi, t, lam=LAMBDA_FIXED):
    a, b = phi * lam, (1 - phi) * lam
    surv = 1 - betainc(a, b, t)
    surv_shift = 1 - betainc(a + 1, b, t)
    return (a / (a + b)) * surv_shift / surv


def solve_group(search_target, hit_target, x0=(0.3, 0.7)):
    def eqs(x):
        phi, t = x
        phi = np.clip(phi, 1e-4, 1 - 1e-4)
        t = np.clip(t, 1e-4, 1 - 1e-4)
        return [search_rate_fn(phi, t) - search_target, hit_rate_fn(phi, t) - hit_target]

    sol = optimize.root(eqs, x0=x0, method="hybr", tol=1e-10)
    phi, t = sol.x
    return phi, t, sol.success


def build_stratum_cells(applicant_pop, outcome, terciles, stratum_col):
    applicant_pop = applicant_pop.copy()
    applicant_pop["tercile"] = applicant_pop["zip3"].map(terciles)
    search = (
        applicant_pop.groupby(["tercile", stratum_col], observed=True)
        .agg(N=("approved", "size"), A=("approved", "sum"))
        .reset_index()
    )

    outcome = outcome.copy()
    outcome["tercile"] = outcome["zip3"].map(terciles)
    hit = (
        outcome.groupby(["tercile", stratum_col], observed=True)
        .agg(Total_resolved=("default", "size"), Defaults=("default", "sum"))
        .reset_index()
    )
    hit["Hit"] = hit["Total_resolved"] - hit["Defaults"]

    data = search.merge(hit, on=["tercile", stratum_col], how="inner")
    data["search_rate_obs"] = data["A"] / data["N"]
    data["hit_rate_obs"] = data["Hit"] / data["Total_resolved"]
    data = data[(data["N"] >= MIN_N_APPLIED) & (data["Total_resolved"] >= MIN_N_RESOLVED)]
    return data


def solve_and_bootstrap(data, stratum_col, rng):
    point_rows = []
    contrast_rows = []
    for stratum, sub in data.groupby(stratum_col, observed=True):
        sub = sub.set_index("tercile").reindex(GROUPS)
        if sub[["N", "Total_resolved"]].isna().any(axis=None):
            continue  # this stratum is missing one of the 3 terciles at min-N
        point = {}
        for g in GROUPS:
            row = sub.loc[g]
            phi, t, ok = solve_group(row["search_rate_obs"], row["hit_rate_obs"])
            point[g] = {"phi": phi, "t": t, "converged": ok}
            point_rows.append(
                {
                    stratum_col: stratum,
                    "tercile": g,
                    "phi": phi,
                    "t": t,
                    "converged": ok,
                    "N": row["N"],
                    "Total_resolved": row["Total_resolved"],
                    "search_rate_obs": row["search_rate_obs"],
                    "hit_rate_obs": row["hit_rate_obs"],
                }
            )
        if not all(point[g]["converged"] for g in GROUPS):
            continue

        boot_t = {g: [] for g in GROUPS}
        for _ in range(N_BOOTSTRAP):
            ok_all = True
            draw = {}
            for g in GROUPS:
                row = sub.loc[g]
                A_star = rng.binomial(int(row["N"]), row["search_rate_obs"])
                Hit_star = rng.binomial(int(row["Total_resolved"]), row["hit_rate_obs"])
                sr_star = A_star / row["N"]
                hr_star = Hit_star / row["Total_resolved"]
                phi, t, ok = solve_group(sr_star, hr_star, x0=(point[g]["phi"], point[g]["t"]))
                if not (ok and 0 < phi < 1 and 0 < t < 1):
                    ok_all = False
                    break
                draw[g] = t
            if ok_all:
                for g in GROUPS:
                    boot_t[g].append(draw[g])

        n_ok = min(len(v) for v in boot_t.values())
        if n_ok < 200:
            continue
        diff = np.array(boot_t["high"][:n_ok]) - np.array(boot_t["low"][:n_ok])
        share_below = (diff < 0).mean()
        contrast_rows.append(
            {
                stratum_col: stratum,
                "n_applied_total": int(sub["N"].sum()),
                "n_resolved_total": int(sub["Total_resolved"].sum()),
                "t_low": point["low"]["t"],
                "t_high": point["high"]["t"],
                "mean_diff_t_high_minus_low": diff.mean(),
                "se_diff": diff.std(ddof=1),
                "ci_2.5%": np.percentile(diff, 2.5),
                "ci_97.5%": np.percentile(diff, 97.5),
                "share_boot_draws_below_0": share_below,
                "boot_p_onesided_H1_diff_lt_0": 1 - share_below,
                "boot_p_twosided_equiv": 2 * min(share_below, 1 - share_below),
                "n_boot": n_ok,
            }
        )
    return pd.DataFrame(point_rows), pd.DataFrame(contrast_rows)


def meta_analyze(contrast_df, label):
    if len(contrast_df) < 2:
        return {
            "label": label,
            "k_strata": len(contrast_df),
            "meta_estimate": np.nan,
            "meta_se": np.nan,
            "meta_p_twosided": np.nan,
            "Q_stat": np.nan,
            "I2_pct": np.nan,
            "note": "fewer than 2 usable strata, cannot meta-analyze",
        }
    est = contrast_df["mean_diff_t_high_minus_low"].values
    se = contrast_df["se_diff"].values
    w = 1.0 / (se**2)
    meta_est = np.sum(w * est) / np.sum(w)
    meta_se = np.sqrt(1.0 / np.sum(w))
    from scipy import stats as scipy_stats

    z = meta_est / meta_se
    p_two = 2 * (1 - scipy_stats.norm.cdf(abs(z)))
    # Cochran's Q for heterogeneity across strata
    Q = np.sum(w * (est - meta_est) ** 2)
    df = len(est) - 1
    I2 = max(0.0, (Q - df) / Q) * 100 if Q > 0 else 0.0
    return {
        "label": label,
        "k_strata": len(contrast_df),
        "meta_estimate": meta_est,
        "meta_se": meta_se,
        "z": z,
        "meta_p_twosided": p_two,
        "Q_stat": Q,
        "df": df,
        "I2_pct": I2,
        "note": "",
    }


def main():

    applicant_pop = build_unrestricted_applicant_population()
    outcome_state = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet", columns=["zip3", "default", "state"]
    )

    zip3_mean = applicant_pop.groupby("zip3")["pct_nonwhite"].mean()
    terciles = pd.qcut(zip3_mean, 3, labels=GROUPS)

    rng = np.random.default_rng(RANDOM_STATE)

    # stratify by year
    print("\n--- stratifying by year ---")
    outcome_year = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet", columns=["zip3", "default", "app_year"]
    ).rename(columns={"app_year": "year"})
    year_data = build_stratum_cells(applicant_pop, outcome_year, terciles, "year")
    print(
        f"[cells] {len(year_data)} (tercile,year) cells pass min-N thresholds "
        f"(N>={MIN_N_APPLIED}, resolved>={MIN_N_RESOLVED})"
    )
    point_year, contrast_year = solve_and_bootstrap(year_data, "year", rng)
    point_year.to_csv(OUT / "tables" / "threshold_by_year_point_estimates.csv", index=False)
    contrast_year.to_csv(OUT / "tables" / "threshold_by_year_contrasts.csv", index=False)
    print(
        contrast_year.to_string(index=False) if len(contrast_year) else "  [no usable year strata]"
    )

    # stratify by census region
    print("\n--- stratifying by census region ---")
    applicant_pop["region"] = applicant_pop["state"].map(REGION_MAP)
    outcome_state["region"] = outcome_state["state"].map(REGION_MAP)
    region_data = build_stratum_cells(
        applicant_pop.dropna(subset=["region"]),
        outcome_state.dropna(subset=["region"]),
        terciles,
        "region",
    )
    print(f"[cells] {len(region_data)} (tercile,region) cells pass min-N thresholds")
    point_region, contrast_region = solve_and_bootstrap(region_data, "region", rng)
    point_region.to_csv(OUT / "tables" / "threshold_by_region_point_estimates.csv", index=False)
    contrast_region.to_csv(OUT / "tables" / "threshold_by_region_contrasts.csv", index=False)
    print(
        contrast_region.to_string(index=False)
        if len(contrast_region)
        else "  [no usable region strata]"
    )

    # meta-analysis
    print("\n--- fixed-effect meta-analysis across strata ---")
    meta_rows = [
        meta_analyze(contrast_year, "by_year"),
        meta_analyze(contrast_region, "by_region"),
    ]
    baseline_path = (
        PROJECT_ROOT / "output" / "tables" / "simoiu_threshold_test_bootstrap_contrasts.csv"
    )
    if baseline_path.exists():
        base = pd.read_csv(baseline_path)
        base_row = base[base["contrast"] == "t_high - t_low"]
        if len(base_row):
            meta_rows.append(
                {
                    "label": "baseline",
                    "k_strata": 1,
                    "meta_estimate": base_row["mean"].values[0],
                    "meta_se": np.nan,
                    "z": np.nan,
                    "meta_p_twosided": base_row["boot_p_twosided_equiv"].values[0],
                    "Q_stat": np.nan,
                    "df": np.nan,
                    "I2_pct": np.nan,
                    "note": "pooled baseline",
                }
            )
    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(OUT / "tables" / "threshold_meta_analysis.csv", index=False)
    print(meta_df.to_string(index=False))

    # forest plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for ax, contrast_df, stratum_col, title in [
        (axes[0], contrast_year, "year", "By year"),
        (axes[1], contrast_region, "region", "By census region"),
    ]:
        if len(contrast_df) == 0:
            ax.set_title(f"{title}: no usable strata")
            continue
        cdf = contrast_df.sort_values(stratum_col)
        y_pos = np.arange(len(cdf))
        ax.errorbar(
            cdf["mean_diff_t_high_minus_low"],
            y_pos,
            xerr=[
                cdf["mean_diff_t_high_minus_low"] - cdf["ci_2.5%"],
                cdf["ci_97.5%"] - cdf["mean_diff_t_high_minus_low"],
            ],
            fmt="o",
            capsize=3,
        )
        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(cdf[stratum_col].astype(str))
        ax.set_xlabel("t_high - t_low (bootstrap 95% CI)")
        ax.set_title(
            f"{title}: threshold contrast per stratum\n"
            "(negative = high-minority group has a more lenient implied threshold)"
        )
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "threshold_forest_plot.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

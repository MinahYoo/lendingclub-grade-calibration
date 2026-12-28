"""Simoiu et al. (2017)의 threshold test를 단순화한 모형 (논문 표 5a).

집단별 승인율과 상환율 두 값에서 phi_g와 t_g를 푼다. 불확실성은 모수적 부트스트랩으로 구한다.
코드의 lambda는 베타분포의 집중도로 논문의 κ에 해당한다.
"""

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
LAMBDA_FIXED = 20.0  # κ
N_BOOTSTRAP = 4000


def build_unrestricted_applicant_population():
    race_panel = pd.read_parquet(PROCESSED_DIR / "zip3_race_panel.parquet")
    race_panel["zip3"] = race_panel["zip3"].astype(str).str.zfill(3)

    acc = pd.read_parquet(PROCESSED_DIR / "accepted_raw.parquet", columns=["zip3", "issue_year"])
    acc["vintage"] = acc["issue_year"].clip(lower=2012, upper=2018)
    acc = acc.merge(
        race_panel[["zip3", "vintage", "pct_nonwhite"]], on=["zip3", "vintage"], how="left"
    )
    acc = acc[acc["pct_nonwhite"].notna()]
    acc["approved"] = 1

    rej = pd.read_parquet(
        PROCESSED_DIR / "rejected_raw.parquet", columns=["zip3", "application_year"]
    )
    rej["vintage"] = rej["application_year"].clip(lower=2012, upper=2018)
    rej = rej.merge(
        race_panel[["zip3", "vintage", "pct_nonwhite"]], on=["zip3", "vintage"], how="left"
    )
    rej = rej[rej["pct_nonwhite"].notna()]
    rej["approved"] = 0

    combined = pd.concat(
        [acc[["zip3", "pct_nonwhite", "approved"]], rej[["zip3", "pct_nonwhite", "approved"]]],
        ignore_index=True,
    )
    return combined


def build_group_data():
    approval = build_unrestricted_applicant_population()
    print(
        f"[population fix] unrestricted applicant universe: {len(approval):,} rows "
        f"(vs. credit_score_proxy-restricted approval_combined.parquet, which drops "
        f"~60% of rejected applicants missing Risk_Score)"
    )
    zip3_mean = approval.groupby("zip3")["pct_nonwhite"].mean()
    terciles = pd.qcut(zip3_mean, 3, labels=GROUPS)
    approval["tercile"] = approval["zip3"].map(terciles)

    search = approval.groupby("tercile", observed=True).agg(
        N=("approved", "size"), A=("approved", "sum")
    )

    outcome = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet", columns=["zip3", "default"]
    )
    outcome["tercile"] = outcome["zip3"].map(terciles)
    hit = outcome.groupby("tercile", observed=True).agg(
        Total_resolved=("default", "size"), Defaults=("default", "sum")
    )
    hit["Hit"] = hit["Total_resolved"] - hit["Defaults"]

    data = search.join(hit).reindex(GROUPS)
    data["search_rate_obs"] = data["A"] / data["N"]
    data["hit_rate_obs"] = data["Hit"] / data["Total_resolved"]
    data.to_csv(OUT / "tables" / "simoiu_threshold_test_group_data.csv")
    print(data)
    return data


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


def main():
    data = build_group_data()

    # point estimates: solve each group's (phi, t) exactly from observed rates
    point = {}
    for g in GROUPS:
        row = data.loc[g]
        phi, t, ok = solve_group(row["search_rate_obs"], row["hit_rate_obs"])
        point[g] = {
            "phi": phi,
            "t": t,
            "converged": ok,
            "search_rate_obs": row["search_rate_obs"],
            "hit_rate_obs": row["hit_rate_obs"],
        }
        print(
            f"  [{g}] phi={phi:.4f} t={t:.4f} converged={ok} "
            f"(search={row['search_rate_obs']:.4f}, hit={row['hit_rate_obs']:.4f})"
        )
    point_df = pd.DataFrame(point).T
    point_df.to_csv(OUT / "tables" / "simoiu_threshold_test_point_estimates.csv")

    # parametric bootstrap: resample binomial counts, re-solve, repeat
    rng = np.random.default_rng(RANDOM_STATE)
    boot = {g: {"phi": [], "t": []} for g in GROUPS}
    for b in range(N_BOOTSTRAP):
        for g in GROUPS:
            row = data.loc[g]
            A_star = rng.binomial(int(row["N"]), row["search_rate_obs"])
            Hit_star = rng.binomial(int(row["Total_resolved"]), row["hit_rate_obs"])
            sr_star = A_star / row["N"]
            hr_star = Hit_star / row["Total_resolved"]
            x0 = (point[g]["phi"], point[g]["t"])
            phi, t, ok = solve_group(sr_star, hr_star, x0=x0)
            if ok and 0 < phi < 1 and 0 < t < 1:
                boot[g]["phi"].append(phi)
                boot[g]["t"].append(t)

    for g in GROUPS:
        n_ok = len(boot[g]["t"])
        print(f"  [{g}] bootstrap: {n_ok}/{N_BOOTSTRAP} draws converged")
        boot[g]["phi"] = np.array(boot[g]["phi"])
        boot[g]["t"] = np.array(boot[g]["t"])

    contrasts = []
    for i, gi in enumerate(GROUPS):
        for j, gj in enumerate(GROUPS):
            if i >= j:
                continue
            n = min(len(boot[gi]["t"]), len(boot[gj]["t"]))
            diff_t = boot[gj]["t"][:n] - boot[gi]["t"][:n]
            diff_phi = boot[gj]["phi"][:n] - boot[gi]["phi"][:n]
            share_below_t = (diff_t < 0).mean()
            share_below_phi = (diff_phi < 0).mean()
            contrasts.append(
                {
                    "contrast": f"t_{gj} - t_{gi}",
                    "mean": diff_t.mean(),
                    "ci_2.5%": np.percentile(diff_t, 2.5),
                    "ci_97.5%": np.percentile(diff_t, 97.5),
                    "share_boot_draws_below_0": share_below_t,
                    "boot_p_onesided_H1_diff_lt_0": 1 - share_below_t,
                    "boot_p_twosided_equiv": 2 * min(share_below_t, 1 - share_below_t),
                    "n_boot": n,
                }
            )
            contrasts.append(
                {
                    "contrast": f"phi_{gj} - phi_{gi}",
                    "mean": diff_phi.mean(),
                    "ci_2.5%": np.percentile(diff_phi, 2.5),
                    "ci_97.5%": np.percentile(diff_phi, 97.5),
                    "share_boot_draws_below_0": share_below_phi,
                    "boot_p_onesided_H1_diff_lt_0": 1 - share_below_phi,
                    "boot_p_twosided_equiv": 2 * min(share_below_phi, 1 - share_below_phi),
                    "n_boot": n,
                }
            )
    contrasts_df = pd.DataFrame(contrasts)
    contrasts_df.to_csv(
        OUT / "tables" / "simoiu_threshold_test_bootstrap_contrasts.csv", index=False
    )
    print(
        "\n--- bootstrap contrasts (H0: no threshold difference; H1 one-sided per predicted "
        "direction; 95% percentile CI) ---"
    )
    print(contrasts_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for g in GROUPS:
        axes[0].hist(boot[g]["t"], bins=50, alpha=0.55, label=f"t_{g}", density=True)
        axes[1].hist(boot[g]["phi"], bins=50, alpha=0.55, label=f"phi_{g}", density=True)
    axes[0].set_title(
        "Bootstrap distribution: implied threshold t_g\n(lower = more lenient approval bar)"
    )
    axes[0].legend()
    axes[1].set_title("Bootstrap distribution: population quality phi_g")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "simoiu_threshold_bootstrap.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

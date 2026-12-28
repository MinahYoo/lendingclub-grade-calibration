"""임계값은 같고 κ_g가 지역 소득에 따라서만 다르다는 제약의 과대식별 검정 (논문 표 5c)."""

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
G = 5
QUINTILE_LABELS = ["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"]
LAMBDA_FIXED_BASELINE = 20.0
N_BOOTSTRAP = 2000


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

    return pd.concat(
        [acc[["zip3", "pct_nonwhite", "approved"]], rej[["zip3", "pct_nonwhite", "approved"]]],
        ignore_index=True,
    )


def search_rate_fn(phi, t, lam):
    a, b = phi * lam, (1 - phi) * lam
    return 1 - betainc(a, b, t)


def hit_rate_fn(phi, t, lam):
    a, b = phi * lam, (1 - phi) * lam
    surv = 1 - betainc(a, b, t)
    surv_shift = 1 - betainc(a + 1, b, t)
    return (a / (a + b)) * surv_shift / surv


def solve_group_free_t(search_target, hit_target, lam, x0=(0.3, 0.7)):
    def eqs(x):
        phi, t = x
        phi = np.clip(phi, 1e-4, 1 - 1e-4)
        t = np.clip(t, 1e-4, 1 - 1e-4)
        return [search_rate_fn(phi, t, lam) - search_target, hit_rate_fn(phi, t, lam) - hit_target]

    sol = optimize.root(eqs, x0=x0, method="hybr", tol=1e-10)
    phi, t = sol.x
    return phi, t, sol.success


def build_quintile_data():
    approval = build_unrestricted_applicant_population()
    zip3_mean_pnw = approval.groupby("zip3")["pct_nonwhite"].mean()
    quintiles = pd.qcut(zip3_mean_pnw, G, labels=QUINTILE_LABELS)
    approval["quintile"] = approval["zip3"].map(quintiles)

    search = approval.groupby("quintile", observed=True).agg(
        N=("approved", "size"), A=("approved", "sum")
    )

    outcome = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet", columns=["zip3", "default"]
    )
    outcome["quintile"] = outcome["zip3"].map(quintiles)
    hit = outcome.groupby("quintile", observed=True).agg(
        Total_resolved=("default", "size"), Defaults=("default", "sum")
    )
    hit["Hit"] = hit["Total_resolved"] - hit["Defaults"]

    data = search.join(hit).reindex(QUINTILE_LABELS)
    data["search_rate_obs"] = data["A"] / data["N"]
    data["hit_rate_obs"] = data["Hit"] / data["Total_resolved"]

    race_panel = pd.read_parquet(PROCESSED_DIR / "zip3_race_panel.parquet")
    race_panel["zip3"] = race_panel["zip3"].astype(str).str.zfill(3)
    zip3_income = race_panel.groupby("zip3")["median_hh_income"].mean()
    zip3_income = zip3_income.reindex(zip3_mean_pnw.index)
    income_std = (zip3_income - zip3_income.mean()) / zip3_income.std()
    ses_by_quintile = income_std.groupby(quintiles, observed=True).mean().reindex(QUINTILE_LABELS)
    data["ses_income_std"] = ses_by_quintile

    data.to_csv(OUT / "tables" / "threshold_lambda_ses_quintile_data.csv")
    print(data)
    return data


def fit_restricted_model(data):
    search_obs = data["search_rate_obs"].values
    hit_obs = data["hit_rate_obs"].values
    N = data["N"].values
    Nres = data["Total_resolved"].values
    ses = data["ses_income_std"].values
    se_search = np.sqrt(search_obs * (1 - search_obs) / N)
    se_hit = np.sqrt(hit_obs * (1 - hit_obs) / Nres)

    def residuals(params):
        t = params[0]
        phi = params[1 : 1 + G]
        b0, b1 = params[1 + G], params[2 + G]
        lam = np.exp(b0 + b1 * ses)
        t_c = np.clip(t, 1e-4, 1 - 1e-4)
        phi_c = np.clip(phi, 1e-4, 1 - 1e-4)
        lam_c = np.clip(lam, 1.0, 500.0)
        model_search = np.array([search_rate_fn(phi_c[i], t_c, lam_c[i]) for i in range(G)])
        model_hit = np.array([hit_rate_fn(phi_c[i], t_c, lam_c[i]) for i in range(G)])
        r_search = (model_search - search_obs) / se_search
        r_hit = (model_hit - hit_obs) / se_hit
        return np.concatenate([r_search, r_hit])

    x0 = np.concatenate([[0.75], np.full(G, 0.4), [np.log(LAMBDA_FIXED_BASELINE), 0.0]])
    res = optimize.least_squares(residuals, x0, method="lm", max_nfev=5000)
    sse = float(np.sum(res.fun**2))
    fitted = {
        "t_shared": res.x[0],
        **{f"phi_{QUINTILE_LABELS[i]}": res.x[1 + i] for i in range(G)},
        "beta0_lambda": res.x[1 + G],
        "beta1_lambda_ses": res.x[2 + G],
        "sse": sse,
        "converged": res.success,
        "cost_fn_evals": res.nfev,
    }
    return fitted, res.x


def multistart_check(data, rng, n_restarts=40):
    search_obs = data["search_rate_obs"].values
    hit_obs = data["hit_rate_obs"].values
    N = data["N"].values
    Nres = data["Total_resolved"].values
    ses = data["ses_income_std"].values
    se_search = np.sqrt(search_obs * (1 - search_obs) / N)
    se_hit = np.sqrt(hit_obs * (1 - hit_obs) / Nres)

    def residuals(params):
        t = params[0]
        phi = params[1 : 1 + G]
        b0, b1 = params[1 + G], params[2 + G]
        lam = np.exp(b0 + b1 * ses)
        t_c = np.clip(t, 1e-4, 1 - 1e-4)
        phi_c = np.clip(phi, 1e-4, 1 - 1e-4)
        lam_c = np.clip(lam, 1.0, 500.0)
        model_search = np.array([search_rate_fn(phi_c[i], t_c, lam_c[i]) for i in range(G)])
        model_hit = np.array([hit_rate_fn(phi_c[i], t_c, lam_c[i]) for i in range(G)])
        return np.concatenate(
            [(model_search - search_obs) / se_search, (model_hit - hit_obs) / se_hit]
        )

    sses, successes = [], []
    for _ in range(n_restarts):
        x0 = np.concatenate(
            [
                [rng.uniform(0.1, 0.9)],
                rng.uniform(0.1, 0.9, size=G),
                [np.log(LAMBDA_FIXED_BASELINE) + rng.normal(0, 1.0), rng.normal(0, 1.0)],
            ]
        )
        try:
            r0 = residuals(x0)
            if not np.all(np.isfinite(r0)):
                raise ValueError("non-finite residual at starting point")
            res = optimize.least_squares(residuals, x0, method="lm", max_nfev=5000)
            sse = float(np.sum(res.fun**2))
            ok = bool(res.success) and np.isfinite(sse)
        except (ValueError, FloatingPointError):
            sse, ok = np.nan, False
        sses.append(sse)
        successes.append(ok)
    sses = np.array(sses)
    finite_sses = sses[np.isfinite(sses)]
    best_sse = float(finite_sses.min()) if finite_sses.size else np.nan
    n_same_optimum = (
        int(np.sum(np.isclose(sses, best_sse, rtol=1e-3, atol=1e-3))) if finite_sses.size else 0
    )
    return {
        "n_restarts": n_restarts,
        "n_converged": int(sum(successes)),
        "best_sse_found": best_sse,
        "n_at_best_optimum": n_same_optimum,
        "sse_values": sses.tolist(),
    }


def parametric_bootstrap_overid_test(data, fitted_params, rng):
    N = data["N"].values
    Nres = data["Total_resolved"].values
    ses = data["ses_income_std"].values

    t_fit, phi_fit = fitted_params[0], fitted_params[1 : 1 + G]
    b0_fit, b1_fit = fitted_params[1 + G], fitted_params[2 + G]
    lam_fit = np.clip(np.exp(b0_fit + b1_fit * ses), 1.0, 500.0)
    true_search = np.array([search_rate_fn(phi_fit[i], t_fit, lam_fit[i]) for i in range(G)])
    true_hit = np.array([hit_rate_fn(phi_fit[i], t_fit, lam_fit[i]) for i in range(G)])

    def residuals_given(search_obs, hit_obs, se_search, se_hit, x0):
        def resid(params):
            t = params[0]
            phi = params[1 : 1 + G]
            b0, b1 = params[1 + G], params[2 + G]
            lam = np.clip(np.exp(b0 + b1 * ses), 1.0, 500.0)
            t_c = np.clip(t, 1e-4, 1 - 1e-4)
            phi_c = np.clip(phi, 1e-4, 1 - 1e-4)
            model_search = np.array([search_rate_fn(phi_c[i], t_c, lam[i]) for i in range(G)])
            model_hit = np.array([hit_rate_fn(phi_c[i], t_c, lam[i]) for i in range(G)])
            return np.concatenate(
                [(model_search - search_obs) / se_search, (model_hit - hit_obs) / se_hit]
            )

        r = optimize.least_squares(resid, x0, method="lm", max_nfev=3000)
        return float(np.sum(r.fun**2)), r.success

    boot_sse = []
    n_fail = 0
    for _ in range(N_BOOTSTRAP):
        A_star = rng.binomial(N, true_search)
        Hit_star = rng.binomial(Nres, true_hit)
        sr_star = A_star / N
        hr_star = Hit_star / Nres
        se_s = np.sqrt(np.clip(sr_star * (1 - sr_star), 1e-8, None) / N)
        se_h = np.sqrt(np.clip(hr_star * (1 - hr_star), 1e-8, None) / Nres)
        sse_b, ok = residuals_given(sr_star, hr_star, se_s, se_h, fitted_params)
        if ok:
            boot_sse.append(sse_b)
        else:
            n_fail += 1
    return np.array(boot_sse), n_fail


def main():
    data = build_quintile_data()

    print("\n--- reference: baseline free-(phi_g,t_g), fixed lambda=20, quintile resolution ---")
    baseline_rows = []
    for q in QUINTILE_LABELS:
        row = data.loc[q]
        phi, t, ok = solve_group_free_t(
            row["search_rate_obs"], row["hit_rate_obs"], LAMBDA_FIXED_BASELINE
        )
        baseline_rows.append({"quintile": q, "phi": phi, "t": t, "converged": ok})
        print(f"  [{q}] phi={phi:.4f} t={t:.4f} converged={ok}")
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(OUT / "tables" / "threshold_lambda_ses_baseline_quintile.csv", index=False)

    print("\n--- fitting restricted model: t shared + phi_g free + lambda_g=exp(b0+b1*ses_g) ---")
    fitted, x_opt = fit_restricted_model(data)
    for k, v in fitted.items():
        print(f"  {k}: {v}")
    pd.DataFrame([fitted]).to_csv(
        OUT / "tables" / "threshold_lambda_ses_restricted_fit.csv", index=False
    )

    print(
        "\n--- multistart check: is this optimum a global-fit artifact of one starting point? ---"
    )
    rng_multistart = np.random.default_rng(RANDOM_STATE)
    ms = multistart_check(data, rng_multistart, n_restarts=40)
    print(
        f"  {ms['n_converged']}/{ms['n_restarts']} restarts converged; "
        f"{ms['n_at_best_optimum']}/{ms['n_restarts']} landed within tolerance of the best "
        f"SSE found ({ms['best_sse_found']:.4f}) -- fit_restricted_model's single-start SSE "
        f"was {fitted['sse']:.4f}"
    )
    pd.DataFrame(
        [
            {
                "n_restarts": ms["n_restarts"],
                "n_converged": ms["n_converged"],
                "n_at_best_optimum": ms["n_at_best_optimum"],
                "best_sse_found": ms["best_sse_found"],
                "single_start_sse": fitted["sse"],
            }
        ]
    ).to_csv(OUT / "tables" / "threshold_lambda_ses_multistart.csv", index=False)

    print(
        "\n--- parametric bootstrap overidentification test (H0: restricted model is the "
        "true data-generating process) ---"
    )
    rng = np.random.default_rng(RANDOM_STATE)
    boot_sse, n_fail = parametric_bootstrap_overid_test(data, x_opt, rng)
    sse_obs = fitted["sse"]
    p_reject = float((boot_sse >= sse_obs).mean()) if len(boot_sse) else np.nan
    overid_result = {
        "sse_observed": sse_obs,
        "n_boot_ok": len(boot_sse),
        "n_boot_fail": n_fail,
        "boot_sse_mean": float(np.mean(boot_sse)) if len(boot_sse) else np.nan,
        "boot_sse_p95": float(np.percentile(boot_sse, 95)) if len(boot_sse) else np.nan,
        "overid_test_p_value": p_reject,
        "df_overidentifying_restrictions": 2 * G - (G + 3),
    }
    pd.DataFrame([overid_result]).to_csv(
        OUT / "tables" / "threshold_lambda_ses_overid_bootstrap.csv", index=False
    )
    print(pd.Series(overid_result))

    # plot: observed vs restricted-model-implied rates
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(G)
    t_fit, phi_fit = x_opt[0], x_opt[1 : 1 + G]
    b0_fit, b1_fit = x_opt[1 + G], x_opt[2 + G]
    ses = data["ses_income_std"].values
    lam_fit = np.clip(np.exp(b0_fit + b1_fit * ses), 1.0, 500.0)
    model_search = [search_rate_fn(phi_fit[i], t_fit, lam_fit[i]) for i in range(G)]
    model_hit = [hit_rate_fn(phi_fit[i], t_fit, lam_fit[i]) for i in range(G)]
    axes[0].plot(x, data["search_rate_obs"].values, "o-", label="observed")
    axes[0].plot(x, model_search, "s--", label="restricted model")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(QUINTILE_LABELS, rotation=30)
    axes[0].set_title("Search (approval) rate")
    axes[0].legend()
    axes[1].plot(x, data["hit_rate_obs"].values, "o-", label="observed")
    axes[1].plot(x, model_hit, "s--", label="restricted model")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(QUINTILE_LABELS, rotation=30)
    axes[1].set_title("Hit (non-default) rate")
    axes[1].legend()
    plt.suptitle("Restricted model (shared threshold + SES-driven lambda) fit vs. observed")
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "threshold_lambda_ses_fit.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

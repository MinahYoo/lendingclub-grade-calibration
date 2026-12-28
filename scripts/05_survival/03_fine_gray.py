"""상환 완료를 경쟁사건으로 둔 Fine-Gray 모형 (논문 표 7).

lifelines에 Fine-Gray 회귀가 없어 Geskus (2011)의 가중치로 자료를 늘린 뒤 시간가변 Cox로 추정한다.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter, CoxTimeVaryingFitter, KaplanMeierFitter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 100_000
COX_VARS = ["pct_nonwhite", "fico_avg", "dti", "emp_length_years", "annual_inc", "revol_util"]
G_FLOOR = 1e-3  # floor on G_hat(T_i) to avoid exploding weights for very-late payoffs


def load_sample():
    df = pd.read_parquet(PROCESSED_DIR / "accepted_survival.parquet")
    df["event_default"] = (df["loan_status"] == "Charged Off").astype(int)
    df["event_payoff"] = (df["loan_status"] == "Fully Paid").astype(int)
    df_500k = df.sample(n=min(500_000, len(df)), random_state=RANDOM_STATE)
    df_fg = df_500k.sample(n=min(SUBSAMPLE_N, len(df_500k)), random_state=RANDOM_STATE)
    df_fg = df_fg.reset_index(drop=True)
    df_fg["id"] = df_fg.index
    # delta: 0=censored, 1=default, 2=payoff
    df_fg["delta"] = 0
    df_fg.loc[df_fg["event_default"] == 1, "delta"] = 1
    df_fg.loc[df_fg["event_payoff"] == 1, "delta"] = 2
    print(
        f"  delta counts: censored={int((df_fg['delta'] == 0).sum()):,}  "
        f"default={int((df_fg['delta'] == 1).sum()):,}  "
        f"payoff={int((df_fg['delta'] == 2).sum()):,}"
    )
    return df_fg


def build_censoring_km(df_fg):
    kmf = KaplanMeierFitter()
    kmf.fit(durations=df_fg["duration_months"], event_observed=(df_fg["delta"] == 0).astype(int))
    return kmf


def build_finegray_long(df_fg, kmf, tau):
    # precompute G_hat at every integer month 0..tau once
    grid = np.arange(0, tau + 1)
    g_grid = kmf.survival_function_at_times(grid).values
    g_lookup = pd.Series(g_grid, index=grid)

    def g_at(t):
        t_clipped = np.clip(np.round(t).astype(int), 0, tau)
        return g_lookup.reindex(t_clipped).values

    keep_cols = ["id", "sub_grade"] + COX_VARS

    # rows for delta in {0, 1}: one row each, standard episode
    base = df_fg[df_fg["delta"].isin([0, 1])].copy()
    base_rows = base[keep_cols].copy()
    base_rows["start"] = 0.0
    base_rows["stop"] = base["duration_months"].values
    base_rows["event"] = (base["delta"] == 1).astype(int).values
    base_rows["weight"] = 1.0

    # delta==2 (payoff): base episode up to T_i, event=0, weight=1
    comp = df_fg[df_fg["delta"] == 2].copy()
    comp_base_rows = comp[keep_cols].copy()
    comp_base_rows["start"] = 0.0
    comp_base_rows["stop"] = comp["duration_months"].values
    comp_base_rows["event"] = 0
    comp_base_rows["weight"] = 1.0

    # delta==2: extension episodes (T_i, tau], one row per integer month
    comp["g_at_Ti"] = np.clip(g_at(comp["duration_months"].values), G_FLOOR, None)
    comp["n_ext"] = (tau - np.round(comp["duration_months"]).astype(int)).clip(lower=0)
    rep = comp.loc[comp.index.repeat(comp["n_ext"])].copy()
    rep["k"] = rep.groupby(level=0).cumcount() + 1
    rep["stop"] = np.round(rep["duration_months"]).astype(int) + rep["k"]
    rep["start"] = rep["stop"] - 1
    rep["event"] = 0
    rep["weight"] = g_at(rep["stop"].values) / rep["g_at_Ti"].values
    ext_rows = rep[keep_cols + ["start", "stop", "event", "weight"]].copy()

    long_df = pd.concat([base_rows, comp_base_rows, ext_rows], ignore_index=True)
    long_df = long_df[long_df["stop"] > long_df["start"]]  # drop zero-length episodes
    return long_df.astype({c: "float64" for c in COX_VARS})


def one_bootstrap_fit(df_fg, seed):
    boot = df_fg.sample(n=len(df_fg), replace=True, random_state=seed).reset_index(drop=True)
    boot["id"] = boot.index
    # must not share an id (they're distinct episodes here)
    tau_b = int(np.ceil(boot["duration_months"].max()))
    try:
        kmf_b = build_censoring_km(boot)
        long_b = build_finegray_long(boot, kmf_b, tau_b)
        ctv_b = CoxTimeVaryingFitter(penalizer=0.001)
        ctv_b.fit(
            long_b,
            id_col="id",
            event_col="event",
            start_col="start",
            stop_col="stop",
            weights_col="weight",
            strata=["sub_grade"],
            robust=False,
            show_progress=False,
        )
        return float(ctv_b.summary.loc["pct_nonwhite", "coef"])
    except Exception as e:
        print(f"    [warn] bootstrap draw {seed} failed: {e}")
        return None


def cluster_bootstrap_pct_nonwhite(df_fg, point_estimate, n_boot=200):
    print(f"\n--- subject-level cluster bootstrap ({n_boot} draws) for pct_nonwhite SE ---")
    coefs = []
    for b in range(n_boot):
        c = one_bootstrap_fit(df_fg, seed=1000 + b)
        if c is not None:
            coefs.append(c)
        if (b + 1) % 25 == 0:
            print(f"  ... {b + 1}/{n_boot} ({len(coefs)} usable so far)")
    coefs = np.array(coefs)
    se_boot = float(coefs.std(ddof=1))
    ci_lo, ci_hi = np.percentile(coefs, [2.5, 97.5])
    z = point_estimate / se_boot
    from scipy.stats import norm

    p_boot = float(2 * (1 - norm.cdf(abs(z))))
    print(f"  usable draws: {len(coefs)}/{n_boot}")
    print(
        f"  bootstrap SE(coef)={se_boot:.4f}  95% CI(coef)=[{ci_lo:.4f}, {ci_hi:.4f}]  "
        f"=> HR 95% CI=[{np.exp(ci_lo):.4f}, {np.exp(ci_hi):.4f}]  "
        f"normal-approx p={p_boot:.4g}"
    )
    return {
        "n_boot": n_boot,
        "n_boot_usable": len(coefs),
        "se_boot": se_boot,
        "coef_ci_lo": ci_lo,
        "coef_ci_hi": ci_hi,
        "hr_ci_lo": float(np.exp(ci_lo)),
        "hr_ci_hi": float(np.exp(ci_hi)),
        "p_value_boot": p_boot,
    }


def main():
    df_fg = load_sample()
    tau = int(np.ceil(df_fg["duration_months"].max()))
    print(
        f"[tau] extending competing-event subjects' artificial risk-set membership up to "
        f"{tau} months (max observed duration in this sample)"
    )

    kmf = build_censoring_km(df_fg)
    long_df = build_finegray_long(df_fg, kmf, tau)
    print(
        f"[augment] {len(df_fg):,} subjects -> {len(long_df):,} long-format episodes "
        f"({len(long_df) / len(df_fg):.1f}x expansion)"
    )
    long_df.to_csv(
        OUT / "tables" / "competing_risks_finegray_long_diagnostics.csv.gz",
        index=False,
        compression="gzip",
    )

    ctv = CoxTimeVaryingFitter(penalizer=0.001)
    ctv.fit(
        long_df,
        id_col="id",
        event_col="event",
        start_col="start",
        stop_col="stop",
        weights_col="weight",
        strata=["sub_grade"],
        robust=False,
        show_progress=True,
    )

    print("\n--- Fine-Gray (subdistribution hazard) summary ---")
    print(ctv.summary[["coef", "exp(coef)", "se(coef)", "p"]])

    out = ctv.summary[["coef", "exp(coef)", "se(coef)", "p"]].reset_index()
    out.columns = [
        "variable",
        "coef_log_subdist_hazard",
        "subdist_hazard_ratio",
        "se_model_based_NOT_clustered",
        "p_value_model_based_NOT_clustered",
    ]
    out.insert(0, "n_subjects", len(df_fg))
    out.insert(0, "model", "Fine-Gray (subdistribution hazard, payoff=competing event)")

    pnw_coef = float(ctv.summary.loc["pct_nonwhite", "coef"])
    boot = cluster_bootstrap_pct_nonwhite(df_fg, pnw_coef, n_boot=200)
    for col, val in [
        ("se_boot", boot["se_boot"]),
        ("p_value_boot", boot["p_value_boot"]),
        ("hr_ci_lo_boot", boot["hr_ci_lo"]),
        ("hr_ci_hi_boot", boot["hr_ci_hi"]),
        ("n_boot_usable", boot["n_boot_usable"]),
    ]:
        out[col] = np.nan
        out.loc[out["variable"] == "pct_nonwhite", col] = val
    out.to_csv(OUT / "tables" / "competing_risks_finegray.csv", index=False)

    # CIF plot: nonparametric Aalen-Johansen CIF for default, by pct_nonwhite tercile
    print("\n--- building CIF plot (Aalen-Johansen, by pct_nonwhite tercile) ---")
    df_fg["tercile"] = pd.qcut(df_fg["pct_nonwhite"], 3, labels=["low", "mid", "high"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for terc in ["low", "mid", "high"]:
        sub = df_fg[df_fg["tercile"] == terc]
        ajf = AalenJohansenFitter()
        ajf.fit(sub["duration_months"], sub["delta"], event_of_interest=1)
        ajf.plot(ax=ax, label=f"pct_nonwhite {terc}")
    ax.set_xlabel("months since origination")
    ax.set_ylabel("cumulative incidence of default")
    ax.set_title(
        "Aalen-Johansen CIF for default, by zip3 pct_nonwhite tercile\n"
        "(payoff treated as competing event, not censoring)"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "competing_risks_cif_by_pct_nonwhite.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

"""κ_g가 집단마다 [3, 200]에서 자유롭게 다를 때 임계값 차이의 경계 (논문 그림 5)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import betainc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_OUT = PROJECT_ROOT / "output"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
GROUPS = ["low", "mid", "high"]
LAMBDA_GRID = [3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 150, 200]
LAMBDA_GRID_ARR = np.array(LAMBDA_GRID)
N_BOOTSTRAP = 1000


def search_rate_fn(phi, t, lam):
    a, b = phi * lam, (1 - phi) * lam
    return 1 - betainc(a, b, t)


def hit_rate_fn(phi, t, lam):
    a, b = phi * lam, (1 - phi) * lam
    surv = 1 - betainc(a, b, t)
    surv_shift = 1 - betainc(a + 1, b, t)
    return (a / (a + b)) * surv_shift / surv


CLIP_LO, CLIP_HI = 1e-4, 1 - 1e-4


def solve_group(search_target, hit_target, lam, x0=(0.3, 0.7)):
    def eqs(x):
        phi, t = x
        phi = np.clip(phi, CLIP_LO, CLIP_HI)
        t = np.clip(t, CLIP_LO, CLIP_HI)
        return [search_rate_fn(phi, t, lam) - search_target, hit_rate_fn(phi, t, lam) - hit_target]

    sol = optimize.root(eqs, x0=x0, method="hybr", tol=1e-10)
    phi, t = sol.x
    margin = 10 * CLIP_LO
    in_domain = (CLIP_LO + margin < phi < CLIP_HI - margin) and (
        CLIP_LO + margin < t < CLIP_HI - margin
    )
    residual_ok = np.max(np.abs(sol.fun)) < 1e-6
    ok = sol.success and in_domain and residual_ok
    return phi, t, ok


def t_curve_over_grid(search_target, hit_target):
    t_vals, phi_vals, ok_vals = [], [], []
    x0 = (0.3, 0.7)
    for lam in LAMBDA_GRID:
        phi, t, ok = solve_group(search_target, hit_target, lam, x0=x0)
        if not ok:
            phi, t, ok = solve_group(search_target, hit_target, lam, x0=(0.3, 0.7))
        t_vals.append(t if ok else np.nan)
        phi_vals.append(phi if ok else np.nan)
        ok_vals.append(ok)
        if ok:
            x0 = (phi, t)
    return np.array(t_vals), np.array(phi_vals), np.array(ok_vals)


def worst_case_bound(t_curve_i, ok_i, t_curve_j, ok_j):
    valid_i = t_curve_i[ok_i]
    valid_j = t_curve_j[ok_j]
    if valid_i.size == 0 or valid_j.size == 0:
        return None
    lam_i_valid = np.array(LAMBDA_GRID_ARR)[ok_i]
    lam_j_valid = np.array(LAMBDA_GRID_ARR)[ok_j]
    diffs = valid_j[:, None] - valid_i[None, :]  # rows=j, cols=i
    jmax, imax = np.unravel_index(np.argmax(diffs), diffs.shape)
    jmin, imin = np.unravel_index(np.argmin(diffs), diffs.shape)
    return {
        "worst_min": float(diffs.min()),
        "worst_max": float(diffs.max()),
        "argmax_lambda_i": float(lam_i_valid[imax]),
        "argmax_lambda_j": float(lam_j_valid[jmax]),
        "argmin_lambda_i": float(lam_i_valid[imin]),
        "argmin_lambda_j": float(lam_j_valid[jmin]),
        "n_valid_i": int(valid_i.size),
        "n_valid_j": int(valid_j.size),
    }


def main():
    data = pd.read_csv(V2_OUT / "tables" / "simoiu_threshold_test_group_data.csv", index_col=0)
    print(data[["search_rate_obs", "hit_rate_obs"]])

    # point identified-set: t_g(lambda) curve per group, observed data
    curves = {}
    rows = []
    for g in GROUPS:
        row = data.loc[g]
        t_vals, phi_vals, ok_vals = t_curve_over_grid(row["search_rate_obs"], row["hit_rate_obs"])
        curves[g] = {"t": t_vals, "phi": phi_vals, "ok": ok_vals}
        n_ok = ok_vals.sum()
        print(
            f"  [{g}] t range over lambda in [{min(LAMBDA_GRID)},{max(LAMBDA_GRID)}]: "
            f"[{np.nanmin(t_vals):.4f}, {np.nanmax(t_vals):.4f}] ({n_ok}/{len(LAMBDA_GRID)} converged)"
        )
        for lam, t, phi, ok in zip(LAMBDA_GRID, t_vals, phi_vals, ok_vals):
            rows.append({"group": g, "lambda": lam, "t": t, "phi": phi, "converged": ok})
    pd.DataFrame(rows).to_csv(
        OUT / "tables" / "threshold_lambda_free_pergroup_curves.csv", index=False
    )

    # worst-case identified set for each pairwise contrast (observed data)
    print("\n--- worst-case identified set per contrast (lambda_i, lambda_j fully independent) ---")
    bound_rows = []
    for i, gi in enumerate(GROUPS):
        for j, gj in enumerate(GROUPS):
            if i >= j:
                continue
            b = worst_case_bound(
                curves[gi]["t"], curves[gi]["ok"], curves[gj]["t"], curves[gj]["ok"]
            )
            if b is None:
                print(
                    f"  [warn] t_{gj} - t_{gi}: 0 converged lambda points for a group -- "
                    f"skipping this contrast (no identified set to bound)"
                )
                continue
            b["contrast"] = f"t_{gj} - t_{gi}"
            zero_in_range = b["worst_min"] <= 0 <= b["worst_max"]
            b["zero_in_worstcase_range"] = zero_in_range
            b["entirely_negative"] = b["worst_max"] < 0
            bound_rows.append(b)
            tag = (
                "STILL entirely negative (0 excluded)"
                if b["entirely_negative"]
                else (
                    "sign CAN be flipped somewhere in the lambda grid"
                    if zero_in_range
                    else "entirely positive"
                )
            )
            print(f"  {b['contrast']}: [{b['worst_min']:.4f}, {b['worst_max']:.4f}]  -> {tag}")
            if zero_in_range:
                print(
                    f"      breakdown near lambda_{gi}={b['argmax_lambda_i']:.0f}, "
                    f"lambda_{gj}={b['argmax_lambda_j']:.0f} (where the gap is closest to/crosses 0)"
                )
    bounds_df = pd.DataFrame(bound_rows)
    bounds_df.to_csv(OUT / "tables" / "threshold_lambda_free_worstcase_bounds.csv", index=False)

    # bootstrap: combine partial identification with sampling uncertainty
    print(f"\n--- binomial bootstrap ({N_BOOTSTRAP} draws) of the worst-case bound ---")
    rng = np.random.default_rng(RANDOM_STATE)
    contrasts = [(gi, gj) for i, gi in enumerate(GROUPS) for j, gj in enumerate(GROUPS) if i < j]
    boot_worst_max = {f"t_{gj} - t_{gi}": [] for gi, gj in contrasts}
    boot_worst_min = {f"t_{gj} - t_{gi}": [] for gi, gj in contrasts}
    n_fail = 0
    for b in range(N_BOOTSTRAP):
        boot_curves = {}
        ok_draw = True
        for g in GROUPS:
            row = data.loc[g]
            A_star = rng.binomial(int(row["N"]), row["search_rate_obs"])
            Hit_star = rng.binomial(int(row["Total_resolved"]), row["hit_rate_obs"])
            sr_star = A_star / row["N"]
            hr_star = Hit_star / row["Total_resolved"]
            t_vals, _, ok_vals = t_curve_over_grid(sr_star, hr_star)
            if ok_vals.sum() < 2:  # need at least 2 grid points to form a range
                ok_draw = False
                break
            boot_curves[g] = {"t": t_vals, "ok": ok_vals}
        if not ok_draw:
            n_fail += 1
            continue
        for gi, gj in contrasts:
            bnd = worst_case_bound(
                boot_curves[gi]["t"],
                boot_curves[gi]["ok"],
                boot_curves[gj]["t"],
                boot_curves[gj]["ok"],
            )
            boot_worst_max[f"t_{gj} - t_{gi}"].append(bnd["worst_max"])
            boot_worst_min[f"t_{gj} - t_{gi}"].append(bnd["worst_min"])
        if (b + 1) % 200 == 0:
            print(f"  ... {b + 1}/{N_BOOTSTRAP}")
    print(f"  bootstrap draws usable: {N_BOOTSTRAP - n_fail}/{N_BOOTSTRAP}")

    boot_rows = []
    for gi, gj in contrasts:
        key = f"t_{gj} - t_{gi}"
        wmax = np.array(boot_worst_max[key])
        wmin = np.array(boot_worst_min[key])
        p95_of_worst_max = float(np.percentile(wmax, 95)) if wmax.size else np.nan
        p50_of_worst_max = float(np.percentile(wmax, 50)) if wmax.size else np.nan
        p5_of_worst_min = float(np.percentile(wmin, 5)) if wmin.size else np.nan
        reject_h0 = bool(p95_of_worst_max < 0) if wmax.size else False
        boot_rows.append(
            {
                "contrast": key,
                "n_boot": wmax.size,
                "boot_worst_max_p50": p50_of_worst_max,
                "boot_worst_max_p95": p95_of_worst_max,
                "boot_worst_min_p5": p5_of_worst_min,
                "reject_H0_onesided_5pct_even_worstcase_lambda": reject_h0,
            }
        )
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT / "tables" / "threshold_lambda_free_bootstrap_bounds.csv", index=False)

    # figures
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for g in GROUPS:
        ax.plot(LAMBDA_GRID, curves[g]["t"], marker="o", label=f"t_{g}(lambda)")
    ax.set_xlabel("lambda_g (group-specific, independently varied)")
    ax.set_ylabel("implied threshold t_g")
    ax.set_title(
        "Identified set of t_g per group\n(lambda_g unrestricted, not shared across groups)"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "threshold_lambda_free_curves.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = bounds_df["contrast"].tolist()
    y = np.arange(len(labels))
    lo = bounds_df["worst_min"].values
    hi = bounds_df["worst_max"].values
    ax.hlines(
        y, lo, hi, color="steelblue", linewidth=6, alpha=0.7, label="worst-case identified set"
    )
    boot_hi = boot_df.set_index("contrast").reindex(labels)["boot_worst_max_p95"].values
    ax.scatter(
        boot_hi, y, color="crimson", zorder=5, label="95th pct of bootstrap worst-case bound"
    )
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("contrast value (t_j - t_i)")
    ax.set_title("Worst-case bounds: contrast survives if the range stays left of 0")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "threshold_lambda_free_worstcase.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

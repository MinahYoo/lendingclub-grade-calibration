"""모든 집단에 같은 κ를 두고 값을 바꿨을 때의 임계값."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import betainc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "output"

GROUPS = ["low", "mid", "high"]
LAMBDAS = [3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 150, 200]


def search_rate_fn(phi, t, lam):
    a, b = phi * lam, (1 - phi) * lam
    return 1 - betainc(a, b, t)


def hit_rate_fn(phi, t, lam):
    a, b = phi * lam, (1 - phi) * lam
    surv = 1 - betainc(a, b, t)
    surv_shift = 1 - betainc(a + 1, b, t)
    return (a / (a + b)) * surv_shift / surv


def solve_group(search_target, hit_target, lam, x0=(0.3, 0.7)):
    def eqs(x):
        phi, t = x
        phi = np.clip(phi, 1e-4, 1 - 1e-4)
        t = np.clip(t, 1e-4, 1 - 1e-4)
        return [search_rate_fn(phi, t, lam) - search_target, hit_rate_fn(phi, t, lam) - hit_target]

    sol = optimize.root(eqs, x0=x0, method="hybr", tol=1e-10)
    phi, t = sol.x
    return phi, t, sol.success


def main():
    data = pd.read_csv(OUT / "tables" / "simoiu_threshold_test_group_data.csv", index_col=0)
    print(data[["search_rate_obs", "hit_rate_obs"]])

    rows = []
    x0_by_group = {g: (0.3, 0.7) for g in GROUPS}
    for lam in LAMBDAS:
        est = {}
        for g in GROUPS:
            row = data.loc[g]
            phi, t, ok = solve_group(
                row["search_rate_obs"], row["hit_rate_obs"], lam, x0=x0_by_group[g]
            )
            if not ok:
                # retry once from the generic default before giving up
                phi, t, ok = solve_group(
                    row["search_rate_obs"], row["hit_rate_obs"], lam, x0=(0.3, 0.7)
                )
            est[g] = {"phi": phi, "t": t, "converged": ok}
            if ok:
                x0_by_group[g] = (phi, t)
        all_converged = all(est[g]["converged"] for g in GROUPS)
        order_preserved = (
            all_converged
            and est["high"]["t"] < est["low"]["t"]
            and est["high"]["t"] < est["mid"]["t"]
        )
        print(
            f"  [lambda={lam:>3}] t_low={est['low']['t']:.4f} t_mid={est['mid']['t']:.4f} "
            f"t_high={est['high']['t']:.4f}  converged={all_converged}  "
            f"(t_high lowest: {order_preserved})"
        )
        for g in GROUPS:
            rows.append(
                {
                    "lambda": lam,
                    "group": g,
                    "phi": est[g]["phi"],
                    "t": est[g]["t"],
                    "converged": est[g]["converged"],
                    "t_high_is_lowest": order_preserved,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tables" / "simoiu_lambda_sensitivity.csv", index=False)

    pivot = out.pivot(index="lambda", columns="group", values="t")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for g in GROUPS:
        ax.plot(pivot.index, pivot[g], marker="o", label=f"t_{g}")
    ax.set_xlabel("lambda (fixed signal precision)")
    ax.set_ylabel("implied threshold t_g")
    ax.set_title(
        "Threshold estimates across lambda values\n(does t_high stay lowest regardless of lambda?)"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "simoiu_lambda_sensitivity.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

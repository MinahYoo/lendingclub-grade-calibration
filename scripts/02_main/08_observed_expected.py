"""등급별 전체 부도율 대비 5분위별 관측 부도율(O/E)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
GRADES = list("ABCDEFG")


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["default", "grade", "pct_nonwhite"],
    ).dropna(subset=["default", "grade", "pct_nonwhite"])
    print(f"[sample] n={len(df):,}")

    df["quintile"] = pd.qcut(
        df["pct_nonwhite"], 5, labels=["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"]
    )

    e_grade = df.groupby("grade")["default"].mean().rename("E_grade")
    print("\n--- E (grade's own pooled default rate = calibration target) ---")
    print(e_grade)

    rows = []
    for grade, g in df.groupby("grade", observed=True):
        e = e_grade.loc[grade]
        for q, gq in g.groupby("quintile", observed=True):
            n = len(gq)
            if n < 200:
                continue
            o = gq["default"].mean()
            # binomial SE on the observed rate, for a rough CI on O/E
            se_o = np.sqrt(o * (1 - o) / n)
            rows.append(
                {
                    "grade": grade,
                    "quintile": q,
                    "n": n,
                    "E_grade": e,
                    "O_observed": o,
                    "O_over_E": o / e,
                    "O_ci_low": max(0, o - 1.96 * se_o),
                    "O_ci_high": o + 1.96 * se_o,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tables" / "calibration_oe_by_grade_quintile.csv", index=False)
    print(f"\n[ok] {len(out)} (grade, quintile) cells with n>=200")
    print(out.to_string(index=False))

    pooled = out.groupby("quintile", observed=True).apply(
        lambda g: pd.Series(
            {
                "n_total": g["n"].sum(),
                "O_over_E_weighted": np.average(g["O_over_E"], weights=g["n"]),
            }
        )
    )
    print("\n--- pooled O/E by minority-share quintile (grade-weighted) ---")
    print(pooled)
    pooled.to_csv(OUT / "tables" / "calibration_oe_pooled_by_quintile.csv")

    # plot: O/E ratio by quintile, one line per grade + pooled bold line
    fig, ax = plt.subplots(figsize=(8, 5.5))
    quintile_order = ["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"]
    for grade in GRADES:
        sub = out[out["grade"] == grade].set_index("quintile").reindex(quintile_order)
        if sub["O_over_E"].notna().sum() < 2:
            continue
        ax.plot(
            quintile_order,
            sub["O_over_E"],
            marker="o",
            alpha=0.5,
            linewidth=1,
            label=f"grade {grade}",
        )
    pooled_ordered = pooled.reindex(quintile_order)
    ax.plot(
        quintile_order,
        pooled_ordered["O_over_E_weighted"],
        marker="s",
        linewidth=3,
        color="black",
        label="pooled (n-weighted)",
    )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="O/E=1 (perfectly calibrated)")
    ax.set_xlabel("zip3 minority-share quintile")
    ax.set_ylabel("Observed / Expected default rate (O/E)")
    ax.set_title(
        "RQ2 calibration evidence: realized default rate relative to\n"
        "each grade's own pooled rate, by zip3 minority-share quintile"
    )
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "calibration_oe_plot.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()

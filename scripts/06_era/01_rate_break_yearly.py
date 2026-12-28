"""등급별 평균 금리가 바뀐 연도."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "tables").mkdir(parents=True, exist_ok=True)

MIN_N_CELL = 200  # minimum n for a (grade/sub_grade, year) cell to be plotted/used


def piecewise_break_search(years, values, weights, min_side=2):
    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(years)
    years, values, weights = years[order], values[order], weights[order]

    def wls_sse(x, y, w):
        if len(x) < 2 or np.all(x == x[0]):
            return np.sum(w * (y - np.average(y, weights=w)) ** 2)
        X = np.vstack([np.ones_like(x), x]).T
        Ws = np.diag(np.sqrt(w))
        beta = np.linalg.lstsq(Ws @ X, Ws @ y, rcond=None)[0]
        resid = y - X @ beta
        return np.sum(w * resid**2)

    sse_single = wls_sse(years, values, weights)

    best = None
    for i in range(min_side, len(years) - min_side + 1):
        break_year = years[i]
        left = years <= years[i - 1]
        right = ~left
        sse = wls_sse(years[left], values[left], weights[left]) + wls_sse(
            years[right], values[right], weights[right]
        )
        if best is None or sse < best["sse"]:
            best = {"break_year": break_year, "sse": sse}

    pct_reduction = (sse_single - best["sse"]) / sse_single * 100 if sse_single > 0 else 0.0
    return {
        "sse_single_line": sse_single,
        "best_break_year": best["break_year"],
        "sse_best_split": best["sse"],
        "pct_sse_reduction": pct_reduction,
    }


def main():

    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_outcome.parquet",
        columns=["grade", "sub_grade", "int_rate", "app_year"],
    ).dropna(subset=["grade", "sub_grade", "int_rate", "app_year"])
    df["app_year"] = df["app_year"].astype(int)
    print(
        f"[load] accepted_outcome: {len(df):,} rows, {df['app_year'].min()}-{df['app_year'].max()}"
    )

    # sub_grade x year mean int_rate
    sg = (
        df.groupby(["sub_grade", "app_year"])["int_rate"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "avg_int_rate", "count": "n"})
    )
    sg.to_csv(OUT / "tables" / "subgrade_int_rate_by_year.csv", index=False)

    # grade x year mean int_rate (coarser, more stable per-cell n)
    gr = (
        df.groupby(["grade", "app_year"])["int_rate"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "avg_int_rate", "count": "n"})
    )
    gr.to_csv(OUT / "tables" / "grade_int_rate_by_year.csv", index=False)

    # plots
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label, g in sg.groupby("sub_grade"):
        g = g[g["n"] >= MIN_N_CELL].sort_values("app_year")
        if len(g) < 3:
            continue
        ax.plot(
            g["app_year"],
            g["avg_int_rate"],
            marker="o",
            markersize=3,
            linewidth=1,
            alpha=0.7,
            label=label,
        )
    ax.set_xlabel("Application/issue year")
    ax.set_ylabel("Mean int_rate (%)")
    ax.set_title(
        "Mean interest rate by sub_grade, over time\n"
        "(each line = one sub_grade; a fixed-grade rate that drifts "
        "over years suggests the grade->rate mapping was re-calibrated)"
    )
    ax.legend(ncol=6, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "subgrade_rate_trend.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, g in gr.groupby("grade"):
        g = g[g["n"] >= MIN_N_CELL].sort_values("app_year")
        if len(g) < 3:
            continue
        ax.plot(g["app_year"], g["avg_int_rate"], marker="o", label=f"grade {label}")
    ax.set_xlabel("Application/issue year")
    ax.set_ylabel("Mean int_rate (%)")
    ax.set_title("Mean interest rate by grade, over time")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "grade_rate_trend.png", dpi=300)
    plt.close()

    # structural break search: per grade, and pooled (grade-weighted avg)
    rows = []
    for grade, g in gr.groupby("grade"):
        g = g[g["n"] >= MIN_N_CELL].sort_values("app_year")
        if len(g) < 5:
            print(f"  [skip] grade {grade}: only {len(g)} year-cells with n>={MIN_N_CELL}")
            continue
        res = piecewise_break_search(g["app_year"], g["avg_int_rate"], g["n"])
        res["grade"] = grade
        res["n_year_cells"] = len(g)
        rows.append(res)
        print(
            f"  [grade {grade}] best break year={res['best_break_year']:.0f}, "
            f"SSE reduction={res['pct_sse_reduction']:.1f}%"
        )

    overall = df.groupby("app_year")["int_rate"].agg(["mean", "count"]).reset_index()
    overall = overall.rename(columns={"mean": "avg_int_rate", "count": "n"})
    res_overall = piecewise_break_search(overall["app_year"], overall["avg_int_rate"], overall["n"])
    res_overall["grade"] = "ALL (grade-pooled level)"
    res_overall["n_year_cells"] = len(overall)
    rows.append(res_overall)
    print(
        f"  [overall level] best break year={res_overall['best_break_year']:.0f}, "
        f"SSE reduction={res_overall['pct_sse_reduction']:.1f}%"
    )

    out = pd.DataFrame(rows).sort_values("pct_sse_reduction", ascending=False)
    out.to_csv(OUT / "tables" / "structural_break_candidates.csv", index=False)

    print("\n--- structural break candidates (sorted by SSE reduction) ---")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

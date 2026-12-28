"""등급별 평균 금리가 바뀐 달."""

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

MIN_N_CELL = 100
GRADES = list("ABCDEFG")


def piecewise_break_search(months_ord, values, weights, min_side=3):
    x = np.asarray(months_ord, dtype=float)
    y = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(x)
    x, y, w = x[order], y[order], w[order]

    def wls_sse(xx, yy, ww):
        if len(xx) < 2 or np.all(xx == xx[0]):
            return np.sum(ww * (yy - np.average(yy, weights=ww)) ** 2)
        X = np.vstack([np.ones_like(xx), xx]).T
        Ws = np.diag(np.sqrt(ww))
        beta = np.linalg.lstsq(Ws @ X, Ws @ yy, rcond=None)[0]
        resid = yy - X @ beta
        return np.sum(ww * resid**2)

    sse_single = wls_sse(x, y, w)
    best = None
    for i in range(min_side, len(x) - min_side + 1):
        left = x <= x[i - 1]
        right = ~left
        sse = wls_sse(x[left], y[left], w[left]) + wls_sse(x[right], y[right], w[right])
        if best is None or sse < best["sse"]:
            best = {"break_idx": i, "sse": sse}
    pct_reduction = (sse_single - best["sse"]) / sse_single * 100 if sse_single > 0 else 0.0
    return {
        "sse_single_line": sse_single,
        "sse_best_split": best["sse"],
        "pct_sse_reduction": pct_reduction,
        "break_ordinal": x[best["break_idx"]],
    }


def main():
    df = pd.read_parquet(
        PROCESSED_DIR / "accepted_raw.parquet",
        columns=["grade", "sub_grade", "int_rate", "issue_d"],
    ).dropna(subset=["grade", "sub_grade", "int_rate", "issue_d"])
    df["month"] = df["issue_d"].dt.to_period("M").dt.to_timestamp()
    print(f"[load] {len(df):,} rows, {df['month'].min().date()} to {df['month'].max().date()}")

    gr = (
        df.groupby(["grade", "month"])["int_rate"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "avg_int_rate", "count": "n"})
    )
    gr.to_csv(OUT / "tables" / "grade_int_rate_by_month.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for label, g in gr.groupby("grade"):
        g = g[g["n"] >= MIN_N_CELL].sort_values("month")
        if len(g) < 6:
            continue
        ax.plot(
            g["month"],
            g["avg_int_rate"],
            marker="o",
            markersize=2,
            linewidth=1,
            label=f"grade {label}",
        )
    ax.set_xlabel("Issue month")
    ax.set_ylabel("Mean int_rate (%)")
    ax.set_title("Mean interest rate by grade, monthly resolution\n")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "grade_rate_trend_monthly.png", dpi=300)
    plt.close()

    rows = []
    month_to_ord = {m: i for i, m in enumerate(sorted(gr["month"].unique()))}
    ord_to_month = {i: m for m, i in month_to_ord.items()}
    for grade, g in gr.groupby("grade"):
        g = g[g["n"] >= MIN_N_CELL].sort_values("month").copy()
        if len(g) < 8:
            print(f"  [skip] grade {grade}: only {len(g)} month-cells with n>={MIN_N_CELL}")
            continue
        g["ord"] = g["month"].map(month_to_ord)
        res = piecewise_break_search(g["ord"], g["avg_int_rate"], g["n"])
        res["grade"] = grade
        res["break_month"] = ord_to_month[int(round(res["break_ordinal"]))]
        res["n_month_cells"] = len(g)
        rows.append(res)
        print(
            f"  [grade {grade}] best break month={res['break_month'].date()}, "
            f"SSE reduction={res['pct_sse_reduction']:.1f}%"
        )

    overall = df.groupby("month")["int_rate"].agg(["mean", "count"]).reset_index()
    overall = overall.rename(columns={"mean": "avg_int_rate", "count": "n"})
    overall = overall[overall["n"] >= MIN_N_CELL].sort_values("month")
    overall["ord"] = overall["month"].map(month_to_ord)
    res_overall = piecewise_break_search(overall["ord"], overall["avg_int_rate"], overall["n"])
    res_overall["grade"] = "ALL (grade-pooled level)"
    res_overall["break_month"] = ord_to_month[int(round(res_overall["break_ordinal"]))]
    res_overall["n_month_cells"] = len(overall)
    rows.append(res_overall)
    print(
        f"  [overall level] best break month={res_overall['break_month'].date()}, "
        f"SSE reduction={res_overall['pct_sse_reduction']:.1f}%"
    )

    out = pd.DataFrame(rows).sort_values("pct_sse_reduction", ascending=False)
    out.to_csv(OUT / "tables" / "monthly_break_candidates.csv", index=False)
    print("\n--- monthly break candidates (sorted by SSE reduction) ---")
    print(
        out[["grade", "break_month", "pct_sse_reduction", "n_month_cells"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()

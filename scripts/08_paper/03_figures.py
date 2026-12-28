"""논문의 그림 1-5를 만든다. 수치는 모두 output/의 CSV에서 읽는다.

그림 1 theory       이론 모형 (데이터 불필요)
그림 2 calibration  02_main/08, 09
그림 3 robustness   02_main/04, 03_robustness/07, 09, 11, 12, 13
그림 4 era          06_era/04, 08_paper/02
그림 5 threshold    04_threshold/01, 06
출력: output/figures/*.png
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from scipy.stats import norm
from scipy.stats import t as tdist

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT_ROOT / "output"
FIG = OUTPUT / "figures"
T1, T2 = OUTPUT / "tables", OUTPUT / "tables"
T3, T4 = OUTPUT / "tables", OUTPUT / "tables"
BLUE, ORANGE, AQUA, GRAY, LIGHT = "#257de0", "#f47230", "#00b894", "#666666", "#c2c2c2"


def set_style():
    names = {f.name for f in fm.fontManager.ttflist}
    fonts = [
        "Noto Sans CJK KR",
        "Noto Sans CJK JP",
        "Noto Sans KR",
        "Apple SD Gothic Neo",
        "AppleGothic",
        "NanumGothic",
        "Malgun Gothic",
    ]
    font = next((f for f in fonts if f in names), None)
    if font is None:
        print("[warn] 한글 글꼴을 찾지 못했다. NanumGothic 등을 설치해야 한글이 보인다.")
    mpl.rcParams.update(
        {
            "font.family": font or "sans-serif",
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.edgecolor": LIGHT,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.labelcolor": "#191919",
            "text.color": "#191919",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e7e7e7",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "savefig.dpi": 300,
        }
    )


def save(fig, name, w_pad=3):
    fig.tight_layout(w_pad=w_pad)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"[ok] {name}.png")


def coef_row(path, **match):
    d = pd.read_csv(path)
    for k, v in match.items():
        d = d[d[k].astype(str).str.contains(v, regex=False)]
    assert len(d) == 1, (path.name, match, len(d))
    return d.iloc[0]


def fig_theory():
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    lam = np.logspace(-1.5, 1.7, 200)
    for t, c in zip((0.5, 1, 1.5), (AQUA, BLUE, ORANGE)):
        s = np.sqrt(1 + 1 / lam)
        y = norm.pdf(t / s) / norm.sf(t / s) / s
        ax[0].plot(lam, y, color=c, lw=2)
        ax[0].text(lam[-1] * 1.15, y[-1], rf"$t-\mu={t}$", va="center", fontsize=8.5)
    ax[0].set(
        xscale="log",
        xlim=(lam[0], lam[-1]),
        xlabel=r"신호정밀도 $\lambda$ (로그 척도)",
        ylabel=r"$E[r\mid s\geq t]-\mu$",
        title="(a) 승인 풀의 평균 잠재 신용도",
    )
    r, t = np.linspace(-3, 4, 2001), 1
    for l, c, n in (
        (0.5, ORANGE, r"정밀도 낮음 ($\lambda_L=0.5$)"),
        (4, BLUE, r"정밀도 높음 ($\lambda_H=4$)"),
    ):
        f = norm.pdf(r) * norm.cdf((r - t) * np.sqrt(l)) / norm.sf(t / np.sqrt(1 + 1 / l))
        ax[1].plot(r, np.cumsum(f) * (r[1] - r[0]), color=c, lw=2, label=n)
    ax[1].legend(loc="upper left")
    ax[1].set(
        ylim=(0, 1.28),
        yticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="잠재 신용도 $r$",
        title=r"(b) 승인 풀의 누적분포 ($t-\mu=1$)",
    )
    save(fig, "theory", 4)


def fig_calibration():
    cell = pd.read_csv(T2 / "calibration_oe_by_grade_quintile.csv")
    pooled = pd.read_csv(T2 / "calibration_oe_pooled_by_quintile.csv")
    aap = pd.read_csv(T3 / "quintile_adjusted_predicted_probabilities.csv")
    x = np.arange(5)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for i, (_, s) in enumerate(cell.groupby("grade")):
        ax[0].plot(
            x, s["O_over_E"], color=LIGHT, lw=1.2, label="개별 등급 (A–G)" if i == 0 else None
        )
    ax[0].plot(
        x, pooled["O_over_E_weighted"], color=BLUE, lw=2.2, marker="o", ms=6, label="전체 등급"
    )
    ax[0].axhline(1, color=GRAY, lw=1, ls="--")
    ax[0].legend(loc="upper left")
    ax[0].set(
        ylim=(0.95, 1.085), ylabel="관측 / 기대 부도율", title="(a) O/E 비율 (재무변수 통제 전)"
    )
    y = 100 * aap["adjusted_predicted_probability"]
    ax[1].errorbar(
        x,
        y,
        [y - 100 * aap["ci_lower_95"], 100 * aap["ci_upper_95"] - y],
        color=BLUE,
        fmt="o",
        ms=6,
        lw=1.6,
        capsize=3,
    )
    ax[1].set(ylabel="부도확률 (%)", title="(b) 평균 조정 예측확률 (통제 후)")
    for a in ax:
        a.set_xticks(x, ["Q1", "Q2", "Q3", "Q4", "Q5"])
        a.set_xlabel("zip3 소수인종 비율 5분위")
        a.grid(axis="x", visible=False)
    save(fig, "calibration")


def fig_robustness():
    B, S = "coef_pct_nonwhite", "std_err"
    main = pd.read_csv(T1 / "stage2_rq2_subgrade_simple_coefs.csv", index_col=0).loc["pct_nonwhite"]
    grade = pd.read_csv(T1 / "stage2_rq2_grade_simple_coefs.csv", index_col=0).loc["pct_nonwhite"]
    z = coef_row(T3 / "rq2_full_sample_zip3_cluster.csv", cluster="zip3")
    per = coef_row(T2 / "rq2_clean_sample_periods.csv", period="2012-2015")
    ses = coef_row(T2 / "rq2_ses_controls_comparison.csv", spec="with area SES controls")
    inter = coef_row(T3 / "state_year_fe_same_sample.csv", spec="interaction")
    add = coef_row(T3 / "state_year_fe_same_sample.csv", spec="additive")
    jk = pd.read_csv(T3 / "rq2_state_jackknife_summary.csv").iloc[0]
    k = norm.ppf(0.975)
    rows = [
        ("기준 명세 (주 군집)", main["coef"], main[S], k),
        ("zip3 군집", z[B], z[S], k),
        ("대등급 고정효과", grade["coef"], grade[S], k),
        ("2012–2015년 대출", per[B], per[S], k),
        ("지역 SES 통제", ses[B], ses[S], k),
        ("주×연도 고정효과", inter[B], inter[S], k),
        ("가법 고정효과 (동일 30만 건)", add[B], add[S], k),
        (
            "주 단위 잭나이프 (30만 건)",
            jk["full_coef"],
            jk["jackknife_se"],
            tdist.ppf(0.975, jk["G_clusters"] - 1),
        ),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    for i, (_, b, s, q) in enumerate(rows):
        ax.errorbar(
            b,
            -i,
            xerr=q * s,
            fmt="o",
            color=BLUE,
            capsize=3,
            ms=6.5 if i == 0 else 5.5,
            lw=2.4 if i == 0 else 1.5,
        )
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.set(xlabel="pct_nonwhite 계수와 95% 신뢰구간", xlim=(-0.02, 0.37))
    ax.grid(axis="y", visible=False)
    save(fig, "robustness")


def fig_era():
    w = pd.read_csv(T3 / "era_gap_regression_windows.csv").set_index("window")
    e = pd.concat(
        [w.filter(like=p, axis=0) for p in ("pre 2012-2014", "post 2015-2016", "post 2017-2018")]
    )
    assert len(e) == 3
    y = pd.read_csv(OUTPUT / "tables/resolved_share_by_year.csv").query("issue_year >= 2012")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
    ax[0].errorbar(
        range(3),
        e["coef_pct_nonwhite"],
        1.96 * e["se"],
        fmt="o",
        color=BLUE,
        ms=6,
        lw=1.6,
        capsize=3,
    )
    ax[0].set_xticks(range(3), ["2012–14", "2015–16", "2017–18"])
    ax[0].set(
        xlim=(-0.5, 2.5), ylim=(0, 0.5), xlabel="대출 실행 시기", title="(a) pct_nonwhite 계수"
    )
    ax[1].bar(y["issue_year"], y["pct_resolved"], color=BLUE, width=0.62)
    for a, b in zip(y["issue_year"], y["pct_resolved"]):
        ax[1].text(a, b + 2, f"{b:.0f}", ha="center", fontsize=8)
    ax[1].set_xticks(list(y["issue_year"]))
    ax[1].set(ylim=(0, 112), xlabel="대출 실행 연도", title="(b) 상환·부도가 확정된 대출 비율 (%)")
    for a in ax:
        a.grid(axis="x", visible=False)
    save(fig, "era")


def fig_threshold():
    c = pd.read_csv(T4 / "threshold_lambda_free_pergroup_curves.csv")
    bound = pd.read_csv(T4 / "threshold_lambda_free_worstcase_bounds.csv").set_index("contrast")
    base = pd.read_csv(T2 / "simoiu_threshold_test_bootstrap_contrasts.csv").set_index("contrast")[
        "mean"
    ]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
    for g, cl, n in (
        ("low", BLUE, "하위 3분위"),
        ("mid", AQUA, "중위 3분위"),
        ("high", ORANGE, "상위 3분위"),
    ):
        s = c[c["group"] == g]
        ax[0].plot(s["lambda"], s["t"], color=cl, lw=1.8, label=n)
    ax[0].set_xscale("log")
    ax[0].set_xticks([3, 10, 30, 100, 200], ["3", "10", "30", "100", "200"])
    ax[0].minorticks_off()
    ax[0].axvline(20, color=GRAY, lw=1, ls="--")
    ax[0].text(21.5, 0.703, r"기준 모형 $\kappa=20$", fontsize=8, color=GRAY)
    ax[0].legend(title="소수인종 비율", title_fontsize=8)
    ax[0].set(
        xlabel=r"집중도 모수 $\kappa$ (로그 척도)",
        ylabel="임계값 $t_g$",
        title=r"(a) $\kappa$에 따른 집단별 임계값",
    )
    rows = [
        ("중위 − 하위", "t_mid - t_low"),
        ("상위 − 하위", "t_high - t_low"),
        ("상위 − 중위", "t_high - t_mid"),
    ]
    for i, (_, k) in enumerate(rows):
        ax[1].plot(
            bound.loc[k, ["worst_min", "worst_max"]].astype(float),
            [2 - i] * 2,
            color=BLUE,
            lw=3,
            solid_capstyle="round",
            label="최악의 경우 경계" if i == 0 else None,
        )
        ax[1].plot(
            base[k],
            2 - i,
            "o",
            color=ORANGE,
            ms=7,
            mec="white",
            mew=1.2,
            label=r"기준 모형 ($\kappa=20$)" if i == 0 else None,
        )
    ax[1].axvline(0, color=GRAY, lw=1, ls="--")
    ax[1].set_yticks([2, 1, 0], [r[0] for r in rows])
    ax[1].legend(loc="upper center", ncol=2, columnspacing=1, handletextpad=0.5)
    ax[1].set(ylim=(-0.5, 3.3), xlabel="임계값 차이", title="(b) 집단 간 차이의 경계")
    ax[1].grid(axis="y", visible=False)
    save(fig, "threshold", 2)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    set_style()
    for f in (fig_theory, fig_calibration, fig_robustness, fig_era, fig_threshold):
        f()


if __name__ == "__main__":
    main()

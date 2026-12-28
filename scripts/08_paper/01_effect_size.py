"""논문 3.4.1절: H2 효과크기와 선형성 검정을 전체 회귀표본에서 계산한다.

03_robustness/08_nonlinearity는 같은 계산을 100만 건 무작위 표본에서 수행한다. 논문 본문의 수치
(10%p당 부도확률 변화, 선형성 검정 p값)는 전체 1,265,210건 기준이므로 이
스크립트가 만든 값을 인용한다.

메모리를 아끼려고 설계행렬을 나누어 만들고 IRLS와 주 단위 군집 표준오차를
직접 계산한다. 계수와 표준오차는 02_main/04_within_grade_default(statsmodels)와
일치해야 한다: 0.1921 (0.0326).

입력: data/processed/accepted_outcome.parquet
출력: output/tables/h2_full_sample_effect_size.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, norm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "output" / "tables"
FIN_VARS = [
    "credit_score_proxy",
    "dti",
    "annual_inc",
    "revol_util",
    "term_months",
    "emp_length_years",
]
CHUNK = 100_000


class ClusterLogit:
    """범주형 고정효과가 있는 로지스틱 회귀 (군집 강건 표준오차)."""

    def __init__(self, df, num_vars, cat_vars, y="default", cluster="state"):
        self.y = df[y].to_numpy(float)
        num = df[num_vars].to_numpy(float)
        self.center, self.scale = num.mean(0), num.std(0)
        self.num = (num - self.center) / self.scale
        self.names = ["const"] + list(num_vars)
        self.cats = []
        for c in cat_vars:
            codes, levels = pd.factorize(df[c], sort=True)
            self.cats.append((codes, len(levels)))
            self.names += [f"{c}_{v}" for v in levels[1:]]
        self.k, self.n = len(self.names), len(df)
        self.g, lev = pd.factorize(df[cluster])
        self.G = len(lev)

    def chunks(self):
        for a in range(0, self.n, CHUNK):
            s = slice(a, min(a + CHUNK, self.n))
            m = s.stop - s.start
            X = np.zeros((m, self.k))
            X[:, 0] = 1
            j = 1 + self.num.shape[1]
            X[:, 1:j] = self.num[s]
            for codes, L in self.cats:
                r = np.flatnonzero(codes[s] > 0)
                X[r, j + codes[s][r] - 1] = 1
                j += L - 1
            yield s, X

    def fit(self, tol=1e-10, max_iter=50):
        b = np.zeros(self.k)
        for _ in range(max_iter):
            H, u = np.zeros((self.k, self.k)), np.zeros(self.k)
            for s, X in self.chunks():
                mu = expit(X @ b)
                H += (X * (mu * (1 - mu))[:, None]).T @ X
                u += X.T @ (self.y[s] - mu)
            step = np.linalg.solve(H, u)
            b += step
            if np.abs(step).max() < tol:
                break
        else:
            raise RuntimeError("IRLS가 수렴하지 않았다")
        S, dens = np.zeros((self.G, self.k)), 0.0
        for s, X in self.chunks():
            mu = expit(X @ b)
            np.add.at(S, self.g[s], X * (self.y[s] - mu)[:, None])
            dens += (mu * (1 - mu)).sum()
        Hi = np.linalg.inv(H)
        c = self.G / (self.G - 1) * (self.n - 1) / (self.n - self.k)
        V = c * Hi @ (S.T @ S) @ Hi
        d = np.ones(self.k)  # 표준화 이전 단위로 되돌린다
        d[1 : 1 + len(self.scale)] = 1 / self.scale
        self.params = pd.Series(b * d, index=self.names)
        self.cov = pd.DataFrame(V * np.outer(d, d), self.names, self.names)
        self.mean_density = dens / self.n
        return self


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cats = ["sub_grade", "app_year", "state"]
    df = pd.read_parquet(
        PROJECT_ROOT / "data/processed/accepted_outcome.parquet",
        columns=["default", "pct_nonwhite"] + cats + FIN_VARS,
    ).dropna()
    print(f"n={len(df):,}")

    m = ClusterLogit(df, FIN_VARS + ["pct_nonwhite"], cats).fit()
    b = m.params["pct_nonwhite"]
    se = np.sqrt(m.cov.loc["pct_nonwhite", "pct_nonwhite"])
    rows = [
        ("n", m.n),
        ("coef", b),
        ("se_state_cluster", se),
        ("p_value", 2 * norm.sf(abs(b / se))),
        ("odds_ratio", np.exp(b)),
        ("ame_per_10pp", m.mean_density * b / 10),
    ]

    df["q"] = pd.qcut(df["pct_nonwhite"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"]).astype(str)
    m = ClusterLogit(df, FIN_VARS + ["pct_nonwhite"], ["q"] + cats).fit()
    q = [f"q_Q{i}" for i in range(2, 6)]
    g = m.params[q].to_numpy()
    wald = float(g @ np.linalg.solve(m.cov.loc[q, q].to_numpy(), g))
    rows += [("linearity_wald", wald), ("linearity_df", 4), ("linearity_p", chi2.sf(wald, 4))]

    out = pd.DataFrame(rows, columns=["quantity", "value"])
    out.to_csv(OUT / "h2_full_sample_effect_size.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

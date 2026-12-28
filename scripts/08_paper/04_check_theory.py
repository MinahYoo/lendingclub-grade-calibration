"""논문 명제 1, 2를 무작위 모수 3,000쌍에서 수치로 점검한다 (증명은 부록 A).

각 쌍에서 정밀도가 낮은 집단의 승인 풀이 (1) 평균 잠재 신용도가 더 낮고
(2) 누적분포가 모든 지점에서 더 높은지(1차 확률지배) 확인한다.
"""

import numpy as np
from scipy.stats import norm


def main(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    r = np.linspace(-9, 9, 6001)
    dr = r[1] - r[0]
    bad_mean = bad_fosd = 0
    for _ in range(n):
        lam_low, lam_high = np.sort(np.exp(rng.uniform(-4, 4, 2)))
        t = rng.uniform(0.001, 3)
        cdf, mean = [], []
        for lam in (lam_low, lam_high):
            f = norm.pdf(r) * norm.cdf((r - t) * np.sqrt(lam)) / norm.sf(t / np.sqrt(1 + 1 / lam))
            cdf.append(np.cumsum(f) * dr)
            mean.append((r * f).sum() * dr)
        bad_mean += mean[0] > mean[1] + 1e-6
        bad_fosd += (cdf[0] - cdf[1]).min() < -1e-5
    print(f"모수 {n}쌍: 명제 1 위반 {bad_mean}건, 명제 2 위반 {bad_fosd}건")


if __name__ == "__main__":
    main()

"""Split conformal 예측 구간.

calibration 점수 s_i = |y_i - ŷ_i| (정규화 버전은 |y_i - ŷ_i| / σ̂_i)의 ceil((n+1)(1-α))번째 값을 q로 두면
새 점이 calibration 점들과 교환 가능(exchangeable)할 때 P(y ∈ [ŷ - q, ŷ + q]) ≥ 1 - α.
보장은 calibration 추출과 새 점 모두에 대한 평균이다. calibration을 하나 고정하면 실제 coverage는
Beta(k, n + 1 - k)를 따라 흔들린다(coverage_spread).
"""
import math

import numpy as np


def conformal_quantile(scores, alpha: float) -> float:
    """점수의 ceil((n+1)(1-α))번째로 작은 값. n이 너무 작아 k > n이면 inf (구간이 무한)."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return float(s[k - 1]) if k <= len(s) else math.inf


def split_interval(pred, scores, alpha: float):
    """폭이 모든 점에서 같은 구간 [ŷ - q, ŷ + q]."""
    q = conformal_quantile(scores, alpha)
    pred = np.asarray(pred, dtype=float)
    return pred - q, pred + q


def normalized_interval(pred, sigma, cal_scores, alpha: float):
    """점마다 폭이 다른 구간 [ŷ - qσ̂, ŷ + qσ̂]. cal_scores는 |y - ŷ| / σ̂로 계산한 값."""
    q = conformal_quantile(cal_scores, alpha)
    pred, sigma = np.asarray(pred, dtype=float), np.asarray(sigma, dtype=float)
    return pred - q * sigma, pred + q * sigma


def coverage_spread(n: int, alpha: float) -> dict:
    """calibration n개를 고정했을 때 실제 coverage의 분포 Beta(k, n+1-k)의 평균과 표준편차."""
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return {"k": k, "mean": 1.0, "sd": 0.0}
    a, b = k, n + 1 - k
    return {"k": k, "mean": a / (a + b), "sd": math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))}


def binned_coverage(y, lo, hi, edges=(30, 80)) -> list:
    """정답 RUL 구간별 coverage, 그 표준오차 sqrt(c(1-c)/n), 평균 폭."""
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    bounds = [-np.inf, *edges, np.inf]
    rows = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = (y >= a) & (y < b)
        n = int(m.sum())
        c = float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m]))) if n else float("nan")
        rows.append({"bin": f"{'' if a == -np.inf else int(a)}-{'' if b == np.inf else int(b)}", "n": n,
                     "coverage": c, "se": math.sqrt(c * (1 - c) / n) if n else float("nan"),
                     "width": float(np.mean(hi[m] - lo[m])) if n else float("nan")})
    return rows

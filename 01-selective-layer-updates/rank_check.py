"""Exact conditional distribution over re-splits of the pooled null books.

Used only after evaluation. All ranks refer to distinct scores. Gate coins
are integrated out. Test labels enter only this retrospective diagnostic, never gate calibration.
"""

import json
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path


def distribution(n, m, alpha):
    # n calibration nulls divide the ordered list into n+1 gaps. Each weak
    # composition of m test nulls across these gaps has equal probability.
    threshold = alpha * (n + 1)
    k = int(threshold)
    if not (m > 0 and 0 < k < n and 0 < threshold - k < 1):
        raise ValueError("require an interior fractional threshold")
    weights = Counter()
    for full in range(m + 1):
        for partial in range(m - full + 1):
            # First k gaps pass, next gap passes with probability threshold−k.
            rate = (full + (threshold - k) * partial) / m
            weights[rate] += comb(full + k - 1, k - 1) * comb(
                m - full - partial + n - k - 1, n - k - 1
            )
    total = comb(m + n, n)
    if sum(weights.values()) != total:
        raise ValueError("missing partition")
    return {r: Fraction(w, total) for r, w in sorted(weights.items())}


def check(summary):
    g = summary["gate"]
    cal = [
        s
        for s, d in zip(g["calibration_score"], g["calibration_delta"], strict=True)
        if d >= 0
    ]
    test = [
        s
        for s, d in zip(
            g["score"], summary["comparisons"]["learned-off"]["per_book"], strict=True
        )
        if d >= 0
    ]
    n, m = len(cal), len(test)
    if len(set(cal + test)) != n + m:
        raise ValueError("ties not supported by this diagnostic")
    alpha = Fraction(str(g["alpha"]))
    threshold = alpha * (n + 1)
    observed = (
        sum(min(1, max(0, threshold - sum(c < s for c in cal))) for s in test) / m
    )
    if abs(float(observed) - g["false_positive_rate"]) > 1e-12:
        raise ValueError("gate mismatch")
    dist = distribution(n, m, alpha)

    def quantile(q):
        cumulative = 0
        for r, p in dist.items():
            cumulative += p
            if cumulative >= q:
                return float(r)
        raise ValueError(q)

    return {
        "calibration_null": n,
        "test_null": m,
        "observed": float(observed),
        "mean": float(sum(r * p for r, p in dist.items())),
        "p05": quantile(Fraction(1, 20)),
        "p95": quantile(Fraction(19, 20)),
        "tail_inclusive": float(sum(p for r, p in dist.items() if r >= observed)),
    }


if __name__ == "__main__":
    data = json.loads((Path(__file__).resolve().parent / "data" / "summary.json").read_text())
    print(json.dumps(check(data), allow_nan=False, indent=2))

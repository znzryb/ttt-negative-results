"""Recompute the gate and paired book-level statistics from released summaries."""

import argparse
import json
from pathlib import Path

import numpy as np

SUMMARY = Path(__file__).resolve().parent / "data" / "summary.json"
CAL, TEST = 64, 96
ALPHA = 0.1
BOOT = {"seed": 551207, "repeats": 50_000, "unit": "book", "percentiles": [2.5, 97.5]}
PRIMARY = ("gate-off", "gate-gated_uniform")


def vector(values, size, name):
    array = np.asarray(values, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain exactly {size} finite numbers")
    return array


def check(name, computed, stored):
    """Allow roundoff from averaging before vs. after subtraction."""
    expected = np.asarray(stored, dtype=float)
    if expected.shape != np.shape(computed) or not np.allclose(
        computed, expected, rtol=0, atol=1e-10, equal_nan=False
    ):
        raise ValueError(f"{name} does not match the released summary")


def gate_probability(null_scores, scores, alpha):
    """Randomized lower-tail rank among non-improving calibration trajectories."""
    if not len(null_scores):
        return np.zeros(len(scores))
    ordered = np.sort(null_scores)
    lower = np.searchsorted(ordered, scores, side="left")
    equal = np.searchsorted(ordered, scores, side="right") - lower
    return np.clip((alpha * (len(ordered) + 1) - lower) / (equal + 1), 0, 1)


def reconstruct(data):
    """Use calibration outcomes only to choose the test books' gate probabilities."""
    if data["calibration_idx"] != list(range(40, 104)) or data["test_idx"] != list(range(104, 200)):
        raise ValueError("Expected 64 calibration books followed by 96 test books in order")
    if data["bootstrap"] != BOOT or data["delta_unit"] != "0.001 nat/token":
        raise ValueError("Unexpected bootstrap specification or NLL units")

    gate = data["gate"]
    check("alpha", ALPHA, gate["alpha"])
    scores = vector(gate["calibration_score"], CAL, "calibration_score")
    delta = vector(gate["calibration_delta"], CAL, "calibration_delta")
    null_scores = scores[delta >= 0]
    check("calibration_null", len(null_scores), gate["calibration_null"])
    p = gate_probability(null_scores, vector(gate["score"], TEST, "score"), ALPHA)
    check("gate probabilities", p, gate["prob"])

    def books(name):
        return vector(data["comparisons"][name]["per_book"], TEST, name)

    learned = books("learned-off")
    uniform = books("uniform-off")
    check("gated_uniform-off", p * uniform, books("gated_uniform-off"))
    # Integrate one shared gate coin per book. Both arms skip when it is closed.
    contrasts = {
        "gate-off": p * learned,
        "gate-gated_uniform": p * (learned - uniform),
        "learned-uniform": learned - uniform,
        # This contrast already comes paired with the no-update arm.
        "all-off": books("all-off"),
    }
    for name, values in contrasts.items():
        check(f"{name} per book", values, books(name))
    return p, contrasts


def verify(data):
    p, contrasts = reconstruct(data)
    # Reuse the same draws for all contrasts. The fit and calibration stay fixed.
    draws = np.random.default_rng(BOOT["seed"]).integers(TEST, size=(BOOT["repeats"], TEST))
    results = {}
    for name, values in contrasts.items():
        means = values[draws].mean(axis=1)
        stats = {
            "mean": values.mean(),
            "ci": np.percentile(means, BOOT["percentiles"]),
            "wins": int((values < 0).sum()),
            "ties": int((values == 0).sum()),
            "losses": int((values > 0).sum()),
        }
        for field, value in stats.items():
            check(f"{name} {field}", value, data["comparisons"][name][field])
        results[name] = stats
    benefit = p.sum() > 0 and all(results[name]["ci"][1] < 0 for name in PRIMARY)
    return p, results, benefit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="?", default=SUMMARY)
    args = parser.parse_args()
    try:
        data = json.loads(args.summary.read_text(encoding="utf-8"))
        p, results, benefit = verify(data)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Verification failed. {error}")

    print(f"{TEST} test books, {BOOT['repeats']:,} paired bootstrap draws")
    print(f"{(p > 0).sum()} books with positive gate probability, {p.sum():.1f} expected admissions")
    print("NLL difference in 0.001 nat/token (lower is better)")
    print("Contrast                Mean       95% interval      Win/Tie/Loss")
    for name, row in results.items():
        lo, hi = row["ci"]
        print(f"{name:21} {row['mean']:+.3f}   [{lo:+.3f}, {hi:+.3f}]      "
              f"{row['wins']:2}/{row['ties']:2}/{row['losses']:2}")
    print("All four comparisons match the released statistics.")
    print("Prespecified benefit criterion " + ("met." if benefit else "not met."))


if __name__ == "__main__":
    main()

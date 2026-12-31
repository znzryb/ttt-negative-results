"""Refit the layer predictors and audit the released window-level measurements."""

import json
from pathlib import Path

import numpy as np

from reproduce import BOOT, CAL, TEST, check, verify

DATA = Path(__file__).resolve().parent / "data"
ARMS = ("off", "all", "uniform", "prefix", "activation", "learned")
SHAPES = {
    "fit_x": (40, 4, 6, 13),
    "fit_y": (40, 4, 6),
    "l4_y": (40, 4, 6),
    "first_x": (3, CAL + TEST, 6, 13),
    "test_x": (TEST, 4, 6, 13),
    "test_y": (TEST, 4, 6),
    "nll": (3, CAL + TEST, 4, len(ARMS)),
}


def validate(arrays):
    if set(arrays) != set(SHAPES):
        raise ValueError("Unexpected window archive keys")
    for name, shape in SHAPES.items():
        a = arrays[name]
        if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError(f"{name} must contain finite floating-point data of shape {shape}")


def predict(train_x, train_y, x, width):
    """Fit separate standardized ridge regressions for each candidate layer."""
    features = train_x[..., :width].reshape(-1, 6, width)
    labels = train_y.reshape(-1, 6)
    mean, scale = features.mean(0), features.std(0)
    scale[scale < 1e-10] = 1
    z = (features - mean) / scale
    bias = labels.mean(0)
    weights = []
    for layer in range(6):
        design = z[:, layer]
        gram = design.T @ design + 32 * np.eye(width)
        target = labels[:, layer] - bias[layer]
        weights.append(np.linalg.solve(gram, design.T @ target))
    return bias + (((x[..., :width] - mean) / scale) * weights).sum(-1)


def check_trajectories(nll, scores, summary):
    """Average paired differences across projections before averaging windows."""
    gate = summary["gate"]
    check("calibration scores", scores[:CAL], gate["calibration_score"])
    check("test scores", scores[CAL:], gate["score"])
    check("off mean", nll[:, CAL:, :, 0].mean(), summary["avg_off_nll"])
    delta = 1000 * (nll - nll[..., :1]).mean(0)
    check("calibration delta", delta[:CAL, :, -1].mean(1), gate["calibration_delta"])
    for i, arm in enumerate(ARMS[1:], start=1):
        stored = summary["comparisons"][arm + "-off"]
        values = delta[CAL:, :, i]
        check(arm + " per book", values.mean(1), stored["per_book"])
        check(arm + " per step", values.mean(0), stored["steps"])


def check_local(arrays, summary, direction):
    """Local choices use the uniform path's states, never the future labels."""
    y = arrays["test_y"]
    choices = {}
    effects = {}
    # Dropping three columns is equivalent to fitting with them set to zero.
    for name, width in (("prefix", 3), ("activation", 7), ("magnitude", 10), ("full", 13)):
        prediction = predict(arrays["fit_x"], arrays["fit_y"], arrays["test_x"], width)
        best = prediction.argmin(-1)
        selected = np.take_along_axis(y, best[..., None], axis=-1)[..., 0]
        effect = 1000 * 0.8 * (selected - y.mean(-1)).mean(1)
        rmse = 1000 * np.sqrt(np.mean((prediction - y) ** 2))
        target = direction[name] if name in direction else summary["local"][name]
        check(name + " RMSE", rmse, target["rmse"])
        check(name + " local effect", effect, target["vs_uniform"]["per_book"])
        choices[name], effects[name] = best, effect

    contrast = direction["full_minus_magnitude"]
    changed = int(np.count_nonzero(choices["full"] != choices["magnitude"]))
    check("changed windows", changed, contrast["changed_windows"])
    check("direction effect", effects["full"] - effects["magnitude"], contrast["effect"]["per_book"])
    # Paired interval for the exploratory local comparison.
    draws = np.random.default_rng(BOOT["seed"]).integers(TEST, size=(BOOT["repeats"], TEST))
    delta = effects["full"] - effects["magnitude"]
    check("direction mean", delta.mean(), contrast["effect"]["mean"])
    ci = np.percentile(delta[draws].mean(axis=1), BOOT["percentiles"])
    check("direction interval", ci, contrast["effect"]["ci"])
    return changed


def check_devices(l4, a100, reference):
    agreement = (l4 < 0) == (a100 < 0)
    best = l4.argmin(-1) == a100.argmin(-1)
    check("same sign", agreement.sum(), reference["same_sign"])
    check("same best layer", best.sum(), reference["same_best"])
    check("sign agreement by step", agreement.sum((0, 2)), reference["same_sign_by_step"])
    check("best agreement by step", best.sum(0), reference["same_best_by_step"])
    check("absolute gap", 1000 * np.abs(l4 - a100).mean(), reference["mean_absolute_gap_millinats"])
    return int(agreement.sum()), int(best.sum())


def refit(folder=DATA):
    with np.load(folder / "windows.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    validate(arrays)
    summary, direction, sensitivity = (
        json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("summary", "direction", "sensitivity")
    )
    check("exploration", 0.2, summary["epsilon"])
    first = predict(arrays["fit_x"], arrays["fit_y"], arrays["first_x"], 13)
    scores = 1000 * (0.8 * first.min(-1) + 0.2 * first.mean(-1)).mean(0)
    check_trajectories(arrays["nll"], scores, summary)
    changed = check_local(arrays, summary, direction)
    sign, best = check_devices(arrays["l4_y"], arrays["fit_y"], sensitivity)
    verify(summary)
    return changed, sign, best


if __name__ == "__main__":
    changed, sign, best = refit()
    print("Verified the refitted scores for 160 books, six paths and paired comparisons.")
    print(f"Adding direction features changed {changed}/384 local layer choices.")
    print(f"L4 and A100 agreed on benefit for {sign}/960 candidates and best layer for {best}/160 windows.")

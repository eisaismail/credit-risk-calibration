"""Replay fixed review budgets on a single saved credit-risk split."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def compare(folder, repeats=1000):
    membership = pd.read_csv(folder / "split_membership.csv").set_index(
        "source_row_id", verify_integrity=True
    ).sort_index()
    if membership.index.hasnans or not membership.partition.isin(
        ["train", "calibration", "test"]
    ).all():
        raise ValueError("Invalid split membership")
    test_ids = membership.index[membership.partition == "test"]

    frames = []
    for model in ("logistic_regression", "gradient_boosting"):
        frame = pd.read_csv(folder / f"{model}_test_probabilities.csv").set_index(
            "row_id", verify_integrity=True
        ).sort_index()
        p = frame.probability_calibrated
        if frame.index.hasnans or not p.between(0, 1).all() or not frame.y_true.isin([0, 1]).all():
            raise ValueError("Invalid input")
        if not frame.index.equals(test_ids):
            raise ValueError(f"{model} predictions must match all held-out test rows")
        frames.append(frame)
    a, b = frames
    if not a.y_true.equals(b.y_true) or len(a) < 20:
        raise ValueError("Require aligned outcomes for at least 20 held-out records")
    y = a.y_true.to_numpy()
    scores = np.stack([f.probability_calibrated for f in frames])
    n = len(y)
    budgets = np.array([5, 10, 20])
    sizes = n * budgets // 100
    rng = np.random.default_rng(42)
    tie = rng.permutation(n)

    def capture(idx):
        ranks = np.array([np.lexsort((tie[idx], -p[idx])) for p in scores])
        return y[idx][ranks].cumsum(axis=1)[:, sizes - 1]

    hits = capture(np.arange(n))
    differences = []
    for _ in range(repeats):
        base, boost = capture(rng.integers(n, size=n))
        differences.append((boost - base) * 1000 / n)
    lo, hi = np.percentile(differences, [2.5, 97.5], axis=0)
    rows = []
    for i, name in enumerate(("logistic", "boosting")):
        for j, k in enumerate(sizes):
            rows.append(dict(model=name, budget_pct=budgets[j], reviewed=k,
                             defaults=hits[i, j], nondefaults=k-hits[i, j],
                             captured_per_1000=1000*hits[i, j]/n,
                             brier=np.mean((scores[i]-y)**2),
                             boost_minus_logistic_per_1000=1000*(hits[1,j]-hits[0,j])/n,
                             delta_low=lo[j], delta_high=hi[j]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(compare(Path(sys.argv[1])).round(5).to_csv(index=False), end="")

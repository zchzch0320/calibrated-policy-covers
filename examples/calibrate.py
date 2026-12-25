"""Solve a small policy-cover LP and compare it with equal sampling."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from acmg_experiments.mixture import solve_frequency_mixture


def main():
    # Three policies always reach event A. Only the fourth reaches B.
    # Each column is a policy, and each row is an observable event.
    frequencies = np.array([[1, 1, 1, 0], [0, 0, 0, 1]], dtype=float)
    equal = np.full(4, 0.25)
    weights, _ = solve_frequency_mixture(frequencies, beta=0.0)

    def coverage(w):
        return np.min((frequencies @ w) / frequencies.max(axis=1))

    for name, policy_mix in [("Equal", equal), ("LP", weights)]:
        a, b = frequencies @ policy_mix
        print(f"{name:5}  P(A)={a:.2f}  P(B)={b:.2f}  min coverage={coverage(policy_mix):.2f}")

    # Individual weights can vary because the first three columns coincide.
    np.testing.assert_allclose(frequencies @ weights, [0.5, 0.5])


if __name__ == "__main__":
    main()

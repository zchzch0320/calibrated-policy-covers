from __future__ import annotations

import numpy as np

from .core import TabularZeroSumMG


def sharp_bridge_game(delta_plus: float = 0.5, delta_minus: float = 0.5) -> tuple[TabularZeroSumMG, np.ndarray]:
    """Horizon-two rank-two tightness family from Proposition 9."""

    h, s, a, b = 2, 3, 2, 2
    p_true = np.zeros((h - 1, s, a, b, s))
    p_hat = np.zeros_like(p_true)
    # State 0 is initial; states 1 and 2 are terminal good/bad states.
    good_true = np.array(
        [[0.5, 0.5 - delta_minus], [0.5 + delta_plus, 0.5]], dtype=float
    )
    good_hat = np.full((a, b), 0.5)
    for aa in range(a):
        for bb in range(b):
            p_true[0, 0, aa, bb, 1] = good_true[aa, bb]
            p_true[0, 0, aa, bb, 2] = 1.0 - good_true[aa, bb]
            p_hat[0, 0, aa, bb, 1] = good_hat[aa, bb]
            p_hat[0, 0, aa, bb, 2] = 1.0 - good_hat[aa, bb]
    # Unreachable rows must still be valid kernels.
    for state in (1, 2):
        p_true[0, state, :, :, state] = 1.0
        p_hat[0, state, :, :, state] = 1.0
    reward = np.zeros((h, s, a, b))
    reward[1, 1] = 1.0
    d0 = np.array([1.0, 0.0, 0.0])
    return TabularZeroSumMG(p_true, reward, d0, "sharp_bridge"), p_hat


def layered_block_game(
    seed: int,
    h: int = 4,
    s: int = 5,
    a: int = 3,
    b: int = 3,
    p_rare: float = 0.1,
    skewed: bool = True,
) -> TabularZeroSumMG:
    """Small latent Block-MG benchmark with controllable reachability."""

    rng = np.random.default_rng(seed)
    p = np.zeros((h - 1, s, a, b, s))
    for t in range(h - 1):
        for state in range(s):
            for aa in range(a):
                for bb in range(b):
                    base = rng.dirichlet(np.full(s, 1.5))
                    route = (state + aa - bb) % max(1, s - 1)
                    structured = np.zeros(s)
                    structured[route] = 1.0
                    row = 0.35 * base + 0.65 * structured
                    if skewed and s > 1:
                        # The last latent state is accessible mainly through one
                        # joint action; p_rare controls the bottleneck strength.
                        if aa == a - 1 and bb == b - 1:
                            row = (1.0 - p_rare) * row
                            row[-1] += p_rare
                        else:
                            row[-1] *= 0.02
                    p[t, state, aa, bb] = row / row.sum()

    # Rewards contain both mixed matrix-game structure and state dependence.
    r = np.zeros((h, s, a, b))
    for t in range(h):
        for state in range(s):
            row_signal = rng.normal(0.0, 0.15, size=(a, 1))
            col_signal = rng.normal(0.0, 0.15, size=(1, b))
            interaction = rng.normal(0.0, 0.2, size=(a, b))
            matrix = 0.5 + row_signal + col_signal + interaction
            if state == s - 1:
                matrix += 0.25 * np.eye(a, b)
            r[t, state] = np.clip(matrix, 0.0, 1.0)
    d0 = np.zeros(s)
    d0[0] = 1.0
    return TabularZeroSumMG(p, r, d0, f"layered_s{seed}")


def deep_coverage_trap_game(
    h: int = 8,
    a: int = 3,
    b: int = 3,
    survival: float = 0.98,
    leak: float = 1e-4,
) -> TabularZeroSumMG:
    """Bilateral deep-chain benchmark separating oracle and uniform cover.

    State 0 is a maximizer-controlled good chain, state 1 is a
    minimizer-controlled bad chain, and state 2 is absorbing.  Surviving one
    more layer requires the last action of the controlling player.  Hence the
    uniform reach probability decays exponentially with depth, whereas the
    privileged centralized cover can select both survival actions.
    """

    if h < 3:
        raise ValueError("deep coverage trap requires h >= 3")
    if a < 2 or b < 2:
        raise ValueError("deep coverage trap requires at least two actions per player")
    if not (0.0 <= leak < survival <= 1.0):
        raise ValueError("require 0 <= leak < survival <= 1")

    s = 3
    good, bad, sink = 0, 1, 2
    p = np.zeros((h - 1, s, a, b, s))
    for t in range(h - 1):
        for aa in range(a):
            for bb in range(b):
                good_stay = survival if aa == a - 1 else leak
                bad_stay = survival if bb == b - 1 else leak
                p[t, good, aa, bb, good] = good_stay
                p[t, good, aa, bb, sink] = 1.0 - good_stay
                p[t, bad, aa, bb, bad] = bad_stay
                p[t, bad, aa, bb, sink] = 1.0 - bad_stay
                p[t, sink, aa, bb, sink] = 1.0

    r = np.zeros((h, s, a, b))
    # Only the final layer is valuable.  The two chains produce symmetric
    # unilateral deviations and keep the game value at zero.
    r[h - 1, good] = 1.0
    r[h - 1, bad] = -1.0
    d0 = np.array([0.5, 0.5, 0.0])
    return TabularZeroSumMG(
        p,
        r,
        d0,
        f"deep_trap_h{h}_survival{survival:.3f}_leak{leak:.1e}",
    )


def occupancy_switch_game(gamma: float) -> TabularZeroSumMG:
    """Smooth interpolation toward the rank-two occupancy obstruction."""

    h, s, a, b = 2, 2, 2, 2
    p = np.zeros((h - 1, s, a, b, s))
    # At stage one, the minimizer routes. gamma=0 is action independent;
    # gamma=1 allows deterministic routing to x or y.
    for state in range(s):
        for aa in range(a):
            p[0, state, aa, 0] = np.array([0.5 + 0.5 * gamma, 0.5 - 0.5 * gamma])
            p[0, state, aa, 1] = np.array([0.5 - 0.5 * gamma, 0.5 + 0.5 * gamma])
    r = np.zeros((h, s, a, b))
    # Matching-pennies columns at both states; routing creates dynamic weights.
    r[1, :, 0, 0] = 0.0
    r[1, :, 1, 0] = 1.0
    r[1, :, 0, 1] = 1.0
    r[1, :, 1, 1] = 0.0
    d0 = np.array([1.0, 0.0])
    return TabularZeroSumMG(p, r, d0, f"occupancy_gamma_{gamma:.2f}")

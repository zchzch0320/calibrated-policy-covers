from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import linprog


Array = np.ndarray


@dataclass(frozen=True)
class TabularZeroSumMG:
    """Finite-horizon simultaneous-move zero-sum Markov game.

    P has shape (H-1, S, A, B, S), R has shape (H, S, A, B), and d0 has
    shape (S,). Rewards are maximizer rewards; the minimizer receives -R.
    """

    P: Array
    R: Array
    d0: Array
    name: str = "game"

    def __post_init__(self) -> None:
        if self.R.ndim != 4:
            raise ValueError("R must have shape (H,S,A,B)")
        h, s, a, b = self.R.shape
        if self.P.shape != (h - 1, s, a, b, s):
            raise ValueError(f"P has shape {self.P.shape}, expected {(h-1,s,a,b,s)}")
        if self.d0.shape != (s,):
            raise ValueError("d0 has wrong shape")
        if not np.allclose(self.P.sum(axis=-1), 1.0, atol=1e-8):
            raise ValueError("transition rows must sum to one")
        if not np.isclose(self.d0.sum(), 1.0):
            raise ValueError("d0 must sum to one")

    @property
    def H(self) -> int:
        return self.R.shape[0]

    @property
    def S(self) -> int:
        return self.R.shape[1]

    @property
    def A(self) -> int:
        return self.R.shape[2]

    @property
    def B(self) -> int:
        return self.R.shape[3]


def _normalize_prob(x: Array) -> Array:
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    z = x.sum()
    if z <= 0:
        return np.ones_like(x) / len(x)
    x = x / z
    x[np.abs(x) < 1e-12] = 0.0
    return x / x.sum()


def solve_matrix_game(matrix: Array) -> tuple[Array, Array, float]:
    """Solve a finite zero-sum matrix game by two linear programs."""

    m = np.asarray(matrix, dtype=float)
    a, b = m.shape
    if np.ptp(m) <= 1e-13:
        pi = np.zeros(a)
        nu = np.zeros(b)
        pi[0] = 1.0
        nu[0] = 1.0
        return pi, nu, float(m[0, 0])

    # Maximizer: max v subject to M^T pi >= v and pi in simplex.
    c_max = np.zeros(a + 1)
    c_max[-1] = -1.0
    aub_max = np.concatenate([-m.T, np.ones((b, 1))], axis=1)
    res_max = linprog(
        c_max,
        A_ub=aub_max,
        b_ub=np.zeros(b),
        A_eq=np.concatenate([np.ones((1, a)), np.zeros((1, 1))], axis=1),
        b_eq=np.ones(1),
        bounds=[(0.0, 1.0)] * a + [(None, None)],
        method="highs",
    )
    # Minimizer: min w subject to M nu <= w and nu in simplex.
    c_min = np.zeros(b + 1)
    c_min[-1] = 1.0
    aub_min = np.concatenate([m, -np.ones((a, 1))], axis=1)
    res_min = linprog(
        c_min,
        A_ub=aub_min,
        b_ub=np.zeros(a),
        A_eq=np.concatenate([np.ones((1, b)), np.zeros((1, 1))], axis=1),
        b_eq=np.ones(1),
        bounds=[(0.0, 1.0)] * b + [(None, None)],
        method="highs",
    )
    if not res_max.success or not res_min.success:
        raise RuntimeError(f"matrix LP failed: {res_max.message}; {res_min.message}")
    pi = _normalize_prob(res_max.x[:a])
    nu = _normalize_prob(res_min.x[:b])
    value = float(pi @ m @ nu)
    return pi, nu, value


def evaluate_pair(game: TabularZeroSumMG, pi: Array, nu: Array) -> tuple[float, Array, Array]:
    """Return start value, stage values, and Q functions for a Markov pair."""

    values = np.zeros((game.H + 1, game.S))
    q_values = np.zeros_like(game.R)
    for h in range(game.H - 1, -1, -1):
        q = game.R[h].copy()
        if h < game.H - 1:
            q += np.einsum("sabx,x->sab", game.P[h], values[h + 1])
        q_values[h] = q
        values[h] = np.einsum("sa,sab,sb->s", pi[h], q, nu[h])
    return float(game.d0 @ values[0]), values, q_values


def backward_nash(game: TabularZeroSumMG) -> tuple[Array, Array, float, Array, Array]:
    """Exact Markov-perfect Nash solution by Shapley backward induction."""

    pi = np.zeros((game.H, game.S, game.A))
    nu = np.zeros((game.H, game.S, game.B))
    values = np.zeros((game.H + 1, game.S))
    q_values = np.zeros_like(game.R)
    for h in range(game.H - 1, -1, -1):
        q = game.R[h].copy()
        if h < game.H - 1:
            q += np.einsum("sabx,x->sab", game.P[h], values[h + 1])
        q_values[h] = q
        for s in range(game.S):
            pi[h, s], nu[h, s], values[h, s] = solve_matrix_game(q[s])
    return pi, nu, float(game.d0 @ values[0]), values, q_values


def best_response_max(game: TabularZeroSumMG, nu: Array) -> tuple[Array, float]:
    pi = np.zeros((game.H, game.S, game.A))
    v = np.zeros((game.H + 1, game.S))
    for h in range(game.H - 1, -1, -1):
        q = game.R[h].copy()
        if h < game.H - 1:
            q += np.einsum("sabx,x->sab", game.P[h], v[h + 1])
        action_values = np.einsum("sab,sb->sa", q, nu[h])
        actions = np.argmax(action_values, axis=1)
        pi[h, np.arange(game.S), actions] = 1.0
        v[h] = action_values[np.arange(game.S), actions]
    return pi, float(game.d0 @ v[0])


def best_response_min(game: TabularZeroSumMG, pi: Array) -> tuple[Array, float]:
    nu = np.zeros((game.H, game.S, game.B))
    v = np.zeros((game.H + 1, game.S))
    for h in range(game.H - 1, -1, -1):
        q = game.R[h].copy()
        if h < game.H - 1:
            q += np.einsum("sabx,x->sab", game.P[h], v[h + 1])
        action_values = np.einsum("sa,sab->sb", pi[h], q)
        actions = np.argmin(action_values, axis=1)
        nu[h, np.arange(game.S), actions] = 1.0
        v[h] = action_values[np.arange(game.S), actions]
    return nu, float(game.d0 @ v[0])


def nash_gap(game: TabularZeroSumMG, pi: Array, nu: Array) -> tuple[float, float, float]:
    _, upper = best_response_max(game, nu)
    _, lower = best_response_min(game, pi)
    return upper - lower, upper, lower


def state_action_occupancy(game: TabularZeroSumMG, pi: Array, nu: Array) -> tuple[Array, Array]:
    d = np.zeros((game.H, game.S))
    rho = np.zeros((game.H, game.S, game.A, game.B))
    d[0] = game.d0
    for h in range(game.H):
        rho[h] = np.einsum("s,sa,sb->sab", d[h], pi[h], nu[h])
        if h < game.H - 1:
            d[h + 1] = np.einsum("sab,sabx->x", rho[h], game.P[h])
    return d, rho


def reward_span_bound(game: TabularZeroSumMG) -> float:
    """Per-stage reward-width bound, preserving the unit-range convention."""
    by_stage = game.R.reshape(game.H, -1)
    return max(1.0, float(np.max(np.ptp(by_stage, axis=1))))


def unilateral_model_errors(
    true_game: TabularZeroSumMG, learned_p: Array, pi_hat: Array, nu_hat: Array
) -> tuple[float, float, float]:
    """Compute reward-span-adjusted unilateral and system TV errors."""

    tv = 0.5 * np.abs(true_game.P - learned_p).sum(axis=-1)
    hmax, smax = true_game.H, true_game.S
    reward_span = reward_span_bound(true_game)

    v_plus = np.zeros((hmax + 1, smax))
    v_minus = np.zeros((hmax + 1, smax))
    v_cent = np.zeros((hmax + 1, smax))
    for h in range(hmax - 2, -1, -1):
        weight = reward_span * (hmax - h - 1)
        q_plus = weight * tv[h] + np.einsum("sabx,x->sab", true_game.P[h], v_plus[h + 1])
        q_minus = weight * tv[h] + np.einsum("sabx,x->sab", true_game.P[h], v_minus[h + 1])
        q_cent = weight * tv[h] + np.einsum("sabx,x->sab", true_game.P[h], v_cent[h + 1])
        v_plus[h] = np.max(np.einsum("sab,sb->sa", q_plus, nu_hat[h]), axis=1)
        v_minus[h] = np.max(np.einsum("sa,sab->sb", pi_hat[h], q_minus), axis=1)
        v_cent[h] = np.max(q_cent.reshape(smax, -1), axis=1)
    return (
        float(true_game.d0 @ v_plus[0]),
        float(true_game.d0 @ v_minus[0]),
        float(true_game.d0 @ v_cent[0]),
    )


def deterministic_policies(h: int, s: int, n_actions: int) -> Iterable[Array]:
    for choices in product(range(n_actions), repeat=h * s):
        policy = np.zeros((h, s, n_actions))
        arr = np.asarray(choices).reshape(h, s)
        for t in range(h):
            policy[t, np.arange(s), arr[t]] = 1.0
        yield policy


def mixture_nash_gap(
    game: TabularZeroSumMG,
    pi_sequence: Sequence[Array],
    nu_sequence: Sequence[Array],
    max_enumeration: int = 200_000,
) -> tuple[float, float, float]:
    """Exact gap of a uniform mixture of policy pairs for small games."""

    n_pi = game.A ** (game.H * game.S)
    n_nu = game.B ** (game.H * game.S)
    if n_pi > max_enumeration or n_nu > max_enumeration:
        raise ValueError("policy space too large for exact mixture evaluation")
    upper = -np.inf
    for pi in deterministic_policies(game.H, game.S, game.A):
        values = [evaluate_pair(game, pi, nu)[0] for nu in nu_sequence]
        upper = max(upper, float(np.mean(values)))
    lower = np.inf
    for nu in deterministic_policies(game.H, game.S, game.B):
        values = [evaluate_pair(game, pi, nu)[0] for pi in pi_sequence]
        lower = min(lower, float(np.mean(values)))
    return upper - lower, upper, lower


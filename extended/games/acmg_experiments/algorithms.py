from __future__ import annotations

from dataclasses import replace

import numpy as np

from .core import (
    TabularZeroSumMG,
    best_response_max,
    best_response_min,
    evaluate_pair,
    solve_matrix_game,
    state_action_occupancy,
)


Array = np.ndarray


def with_kernel(game: TabularZeroSumMG, kernel: Array, name: str | None = None) -> TabularZeroSumMG:
    return replace(game, P=np.asarray(kernel), name=name or f"{game.name}_kernel")


def uniform_occupancy(game: TabularZeroSumMG) -> Array:
    pi = np.ones((game.H, game.S, game.A)) / game.A
    nu = np.ones((game.H, game.S, game.B)) / game.B
    return state_action_occupancy(game, pi, nu)[1]


def target_reachability_policy(game: TabularZeroSumMG, target_h: int, target_s: int) -> tuple[Array, float]:
    """Privileged centralized policy maximizing visitation of one latent state."""

    omega = np.zeros((game.H, game.S), dtype=int)
    v = np.zeros((target_h + 1, game.S))
    v[target_h, target_s] = 1.0
    for h in range(target_h - 1, -1, -1):
        q = np.einsum("sabx,x->sab", game.P[h], v[h + 1])
        flat = q.reshape(game.S, -1)
        omega[h] = np.argmax(flat, axis=1)
        v[h] = np.max(flat, axis=1)
    return omega, float(game.d0 @ v[0])


def centralized_state_occupancy(game: TabularZeroSumMG, omega: Array) -> Array:
    d = np.zeros((game.H, game.S))
    d[0] = game.d0
    for h in range(game.H - 1):
        joint = omega[h]
        aa = joint // game.B
        bb = joint % game.B
        rows = game.P[h, np.arange(game.S), aa, bb]
        d[h + 1] = d[h] @ rows
    return d


def latent_oracle_cover(game: TabularZeroSumMG, min_reach: float = 1e-10) -> tuple[Array, list[int]]:
    """Stagewise policy cover using privileged latent reachability planning."""

    rho = np.zeros((game.H, game.S, game.A, game.B))
    sizes: list[int] = []
    for h in range(game.H):
        occupancies = []
        for state in range(game.S):
            omega, reach = target_reachability_policy(game, h, state)
            if reach > min_reach:
                occupancies.append(centralized_state_occupancy(game, omega)[h])
        if not occupancies:
            occupancies = [np.zeros(game.S)]
            occupancies[0][np.argmax(game.d0)] = 1.0
        state_law = np.mean(occupancies, axis=0)
        rho[h] = state_law[:, None, None] / (game.A * game.B)
        sizes.append(len(occupancies))
    return rho, sizes


def behavior_mixture_rho(game: TabularZeroSumMG, pi: Array, nu: Array, epsilon: float) -> Array:
    on_policy = state_action_occupancy(game, pi, nu)[1]
    return (1.0 - epsilon) * on_policy + epsilon * uniform_occupancy(game)


def _sample_contexts(rho_h: Array, n: int, rng: np.random.Generator) -> tuple[Array, Array, Array]:
    flat = rho_h.reshape(-1)
    if flat.sum() <= 0:
        raise ValueError("empty context distribution")
    flat = flat / flat.sum()
    idx = rng.choice(len(flat), size=n, p=flat)
    s, a, b = np.unravel_index(idx, rho_h.shape)
    return s, a, b


def fit_tabular_mle(
    game: TabularZeroSumMG,
    rho: Array,
    n_per_stage: int,
    rng: np.random.Generator,
    alpha: float = 0.5,
) -> tuple[Array, Array]:
    """Proper tabular transition MLE with symmetric Dirichlet smoothing."""

    p_hat = np.zeros_like(game.P)
    counts_all = np.zeros((game.H - 1, game.S, game.A, game.B), dtype=int)
    for h in range(game.H - 1):
        s, a, b = _sample_contexts(rho[h], n_per_stage, rng)
        counts = np.full((game.S, game.A, game.B, game.S), alpha, dtype=float)
        for ss, aa, bb in zip(s, a, b):
            nxt = rng.choice(game.S, p=game.P[h, ss, aa, bb])
            counts[ss, aa, bb, nxt] += 1.0
            counts_all[h, ss, aa, bb] += 1
        p_hat[h] = counts / counts.sum(axis=-1, keepdims=True)
    return p_hat, counts_all


def weighted_tv_moments(game: TabularZeroSumMG, p_hat: Array, rho: Array) -> tuple[float, float]:
    tv = 0.5 * np.abs(game.P - p_hat).sum(axis=-1)
    mass = rho[: game.H - 1]
    denom = mass.sum()
    return float((mass * tv).sum() / denom), float((mass * tv**2).sum() / denom)


def matrix_multiplicative_weights(matrix: Array, iterations: int) -> tuple[Array, Array, float, float, float]:
    """Explicit full-information matrix updates and average actions."""

    m = np.asarray(matrix, dtype=float)
    a, b = m.shape
    pi = np.ones(a) / a
    nu = np.ones(b) / b
    avg_pi = np.zeros(a)
    avg_nu = np.zeros(b)
    scale = max(1.0, float(np.max(np.abs(m))))
    eta = np.sqrt(2.0 * np.log(max(a, b, 2)) / max(iterations, 1)) / scale
    for _ in range(iterations):
        avg_pi += pi
        avg_nu += nu
        gain = m @ nu
        loss = m.T @ pi
        log_pi = np.log(np.maximum(pi, 1e-300)) + eta * gain
        log_nu = np.log(np.maximum(nu, 1e-300)) - eta * loss
        log_pi -= log_pi.max()
        log_nu -= log_nu.max()
        pi = np.exp(log_pi)
        nu = np.exp(log_nu)
        pi /= pi.sum()
        nu /= nu.sum()
    avg_pi /= iterations
    avg_nu /= iterations
    value = float(avg_pi @ m @ avg_nu)
    plus = float(np.max(m @ avg_nu) - value)
    minus = float(value - np.min(avg_pi @ m))
    return avg_pi, avg_nu, value, plus, minus


def matrix_multiplicative_weights_batch(
    matrices: Array,
    iterations: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Vectorized MW solves for all state matrices at one stage."""

    m = np.asarray(matrices, dtype=float)
    n_states, a, b = m.shape
    pi = np.ones((n_states, a)) / a
    nu = np.ones((n_states, b)) / b
    avg_pi = np.zeros_like(pi)
    avg_nu = np.zeros_like(nu)
    scale = np.maximum(1.0, np.max(np.abs(m), axis=(1, 2)))
    eta = np.sqrt(2.0 * np.log(max(a, b, 2)) / max(iterations, 1)) / scale
    for _ in range(iterations):
        avg_pi += pi
        avg_nu += nu
        gain = np.einsum("sab,sb->sa", m, nu)
        loss = np.einsum("sab,sa->sb", m, pi)
        log_pi = np.log(np.maximum(pi, 1e-300)) + eta[:, None] * gain
        log_nu = np.log(np.maximum(nu, 1e-300)) - eta[:, None] * loss
        log_pi -= log_pi.max(axis=1, keepdims=True)
        log_nu -= log_nu.max(axis=1, keepdims=True)
        pi = np.exp(log_pi)
        nu = np.exp(log_nu)
        pi /= pi.sum(axis=1, keepdims=True)
        nu /= nu.sum(axis=1, keepdims=True)
    avg_pi /= iterations
    avg_nu /= iterations
    value = np.einsum("sa,sab,sb->s", avg_pi, m, avg_nu)
    plus = np.max(np.einsum("sab,sb->sa", m, avg_nu), axis=1) - value
    minus = value - np.min(np.einsum("sa,sab->sb", avg_pi, m), axis=1)
    return avg_pi, avg_nu, value, plus, minus


def solve_local_matrix(
    matrix: Array,
    solver: str,
    iterations: int,
) -> tuple[Array, Array, float, float, float]:
    """Solve one PE matrix either iteratively or by an exact local LP."""

    if solver == "mw":
        return matrix_multiplicative_weights(matrix, iterations)
    if solver != "lp":
        raise ValueError(f"unknown local matrix solver: {solver}")
    pi, nu, value = solve_matrix_game(matrix)
    plus = float(np.max(matrix @ nu) - value)
    minus = float(value - np.min(pi @ matrix))
    return pi, nu, value, plus, minus


def backward_average_pe(
    true_game: TabularZeroSumMG,
    pe_kernel: Array,
    rho: Array,
    n_per_stage: int,
    matrix_iterations: int,
    rng: np.random.Generator,
    matrix_solver: str = "mw",
) -> tuple[Array, Array, Array, Array, dict[str, float]]:
    """Backward average PE using cover contexts and samples from pe_kernel."""

    pi = np.zeros((true_game.H, true_game.S, true_game.A))
    nu = np.zeros((true_game.H, true_game.S, true_game.B))
    q_hat = np.zeros_like(true_game.R)
    v_hat = np.zeros((true_game.H + 1, true_game.S))
    pe_l1 = 0.0
    delta_plus = 0.0
    delta_minus = 0.0
    for h in range(true_game.H - 1, -1, -1):
        exact_target = true_game.R[h].copy()
        if h < true_game.H - 1:
            exact_target += np.einsum("sabx,x->sab", pe_kernel[h], v_hat[h + 1])
            s, a, b = _sample_contexts(rho[h], n_per_stage, rng)
            sums = np.zeros((true_game.S, true_game.A, true_game.B))
            counts = np.zeros_like(sums, dtype=int)
            for ss, aa, bb in zip(s, a, b):
                nxt = rng.choice(true_game.S, p=pe_kernel[h, ss, aa, bb])
                target = true_game.R[h, ss, aa, bb] + v_hat[h + 1, nxt]
                sums[ss, aa, bb] += target
                counts[ss, aa, bb] += 1
            # Unseen contexts retain the known immediate reward; this makes the
            # undercoverage failure explicit instead of using privileged data.
            q = true_game.R[h].copy()
            seen = counts > 0
            q[seen] = sums[seen] / counts[seen]
        else:
            q = exact_target
        q_hat[h] = q
        pe_l1 += float(np.sum(rho[h] * np.abs(q - exact_target)))
        if matrix_solver == "mw":
            pi_h, nu_h, value_h, dp_h, dm_h = matrix_multiplicative_weights_batch(
                q, matrix_iterations
            )
            pi[h], nu[h], v_hat[h] = pi_h, nu_h, value_h
            delta_plus = max(delta_plus, float(np.max(dp_h)))
            delta_minus = max(delta_minus, float(np.max(dm_h)))
        else:
            for state in range(true_game.S):
                (
                    pi[h, state],
                    nu[h, state],
                    v_hat[h, state],
                    dp,
                    dm,
                ) = solve_local_matrix(q[state], matrix_solver, matrix_iterations)
                delta_plus = max(delta_plus, dp)
                delta_minus = max(delta_minus, dm)
    diagnostics = {
        "pe_l1_sum": pe_l1,
        "matrix_delta_plus_max": delta_plus,
        "matrix_delta_minus_max": delta_minus,
    }
    return pi, nu, q_hat, v_hat, diagnostics


def proposition26_sequence_audit(
    game: TabularZeroSumMG,
    rounds: int,
) -> dict[str, float]:
    """Compute the Proposition 26 quantities from realized policy sequences.

    The construction is the odd/even sequence in the proof: the maximizer
    learner plays action 0, its fixed comparator plays action 1, and the
    minimizer jointly selects the routing action and the local payoff columns.
    No regret or occupancy quantity is inserted analytically.
    """

    if game.H != 2 or game.S != 2 or game.A != 2 or game.B != 2:
        raise ValueError("Proposition 26 audit expects the 2x2 horizon-two family")
    if rounds <= 0 or rounds % 2:
        raise ValueError("rounds must be positive and even")

    learner = np.zeros((game.H, game.S, game.A))
    comparator = np.zeros_like(learner)
    learner[..., 0] = 1.0
    comparator[..., 0] = 1.0
    comparator[1, :, :] = 0.0
    comparator[1, :, 1] = 1.0

    local_vectors = []
    reached_distributions = []
    weighted_regrets = []
    for k in range(rounds):
        nu = np.zeros((game.H, game.S, game.B))
        if k % 2 == 0:
            # Route toward x; use + at x and - at y.
            nu[0, :, 0] = 1.0
            nu[1, 0, 0] = 1.0
            nu[1, 1, 1] = 1.0
        else:
            # Route toward y and reverse the local columns.
            nu[0, :, 1] = 1.0
            nu[1, 0, 1] = 1.0
            nu[1, 1, 0] = 1.0
        d, _ = state_action_occupancy(game, learner, nu)
        learner_local = np.einsum("sa,sab,sb->s", learner[1], game.R[1], nu[1])
        comparator_local = np.einsum("sa,sab,sb->s", comparator[1], game.R[1], nu[1])
        local = comparator_local - learner_local
        local_vectors.append(local)
        reached_distributions.append(d[1])
        weighted_regrets.append(float(d[1] @ local))

    local_array = np.asarray(local_vectors)
    occupancy_array = np.asarray(reached_distributions)
    statewise_cumulative = local_array.sum(axis=0)

    # Compute chi_h(q_h) and the density-ratio diagnostic from actual extreme
    # routing policies, using the uniform terminal reference q=(1/2,1/2).
    q = np.ones(game.S) / game.S
    route_distributions = []
    for route_action in range(game.B):
        nu = np.zeros((game.H, game.S, game.B))
        nu[..., 0] = 1.0
        nu[0, :, :] = 0.0
        nu[0, :, route_action] = 1.0
        d, _ = state_action_occupancy(game, learner, nu)
        route_distributions.append(d[1])
    route_distributions = np.asarray(route_distributions)

    return {
        "statewise_regret_per_round": float(np.max(np.abs(statewise_cumulative)) / rounds),
        "dynamic_regret_per_round": float(np.sum(weighted_regrets) / rounds),
        "xi_h": float(np.max(np.sum(np.abs(route_distributions - q), axis=1))),
        "kappa_state": float(np.max(route_distributions / q)),
        "local_vector_balance_error": float(np.max(np.abs(statewise_cumulative))),
        "occupancy_simplex_error": float(np.max(np.abs(occupancy_array.sum(axis=1) - 1.0))),
    }


def average_pe_exact_rhs(
    learned_game: TabularZeroSumMG,
    pi: Array,
    nu: Array,
    q_hat: Array,
    v_hat: Array,
) -> tuple[float, float, float]:
    """Exact RHS of the deterministic average-PE backward theorem."""

    pi_br, _ = best_response_max(learned_game, nu)
    nu_br, _ = best_response_min(learned_game, pi)
    rho_plus = state_action_occupancy(learned_game, pi_br, nu)[1]
    rho_minus = state_action_occupancy(learned_game, pi, nu_br)[1]
    rhs_plus = 0.0
    rhs_minus = 0.0
    for h in range(learned_game.H):
        target = learned_game.R[h].copy()
        if h < learned_game.H - 1:
            target += np.einsum("sabx,x->sab", learned_game.P[h], v_hat[h + 1])
        e = np.abs(q_hat[h] - target)
        local_value = np.einsum("sa,sab,sb->s", pi[h], q_hat[h], nu[h])
        dp = np.max(np.einsum("sab,sb->sa", q_hat[h], nu[h]), axis=1) - local_value
        dm = local_value - np.min(np.einsum("sa,sab->sb", pi[h], q_hat[h]), axis=1)
        rhs_plus += float(np.sum(rho_plus[h] * (e + dp[:, None, None])))
        rhs_minus += float(np.sum(rho_minus[h] * (e + dm[:, None, None])))
    return rhs_plus + rhs_minus, rhs_plus, rhs_minus


def _exp_update(base: Array, signal: Array, step: float) -> Array:
    logits = np.log(np.maximum(base, 1e-300)) + step * signal
    logits -= logits.max(axis=-1, keepdims=True)
    out = np.exp(logits)
    return out / out.sum(axis=-1, keepdims=True)


def exact_mirror_prox(
    game: TabularZeroSumMG, rounds: int, step_size: float | None = None
) -> tuple[list[Array], list[Array], Array, Array]:
    """Known-model, exact-critic version of the diagnostic pointwise actor."""

    eta = step_size or np.sqrt(np.log(game.A + game.B) / rounds) / (4.0 * game.H)
    pi = np.ones((game.H, game.S, game.A)) / game.A
    nu = np.ones((game.H, game.S, game.B)) / game.B
    predictors_pi: list[Array] = []
    predictors_nu: list[Array] = []
    for _ in range(rounds):
        _, _, q_base = evaluate_pair(game, pi, nu)
        m_pi = np.einsum("hsab,hsb->hsa", q_base, nu)
        m_nu = np.einsum("hsa,hsab->hsb", pi, q_base)
        pred_pi = _exp_update(pi, m_pi, eta)
        pred_nu = _exp_update(nu, -m_nu, eta)
        _, _, q_pred = evaluate_pair(game, pred_pi, pred_nu)
        g_pi = np.einsum("hsab,hsb->hsa", q_pred, pred_nu)
        g_nu = np.einsum("hsa,hsab->hsb", pred_pi, q_pred)
        pi = _exp_update(pi, g_pi, eta)
        nu = _exp_update(nu, -g_nu, eta)
        predictors_pi.append(pred_pi.copy())
        predictors_nu.append(pred_nu.copy())
    return predictors_pi, predictors_nu, pi, nu

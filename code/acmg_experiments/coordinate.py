"""Computable hidden-coordinate models; observation enumeration is evaluator-only."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .core import TabularZeroSumMG, nash_gap, solve_matrix_game
from .pce import ObservationBlockGame


@dataclass(frozen=True)
class CoordinateDecoder:
    coordinate: int
    name: str

    def __call__(self, x):
        out = (np.asarray(x, dtype=np.int64) >> self.coordinate) & 1
        return int(out) if out.ndim == 0 else out


class CoordinateGame(ObservationBlockGame):
    def __init__(self, latent_game, p=4, true_coordinate=0):
        if not 2 <= p <= 20 or not 0 <= true_coordinate < p:
            raise ValueError('finite benchmark requires 2 <= p <= 20')
        self.p, self.true_coordinate = p, true_coordinate
        self.width = 1 << p
        super().__init__(latent_game, nuisance_size=1 << (p - 1))
        if self.S != 2:
            raise ValueError('coordinate class has two latent states')

    def observation_id(self, stage, latent, nuisance):
        i = self.true_coordinate
        low = int(nuisance) & ((1 << i) - 1)
        high = int(nuisance) >> i
        return stage * self.width + low + (int(latent) << i) + (high << (i + 1))

    def _decode_id(self, observation):
        h, x = divmod(int(observation), self.width)
        i = self.true_coordinate
        return h, (x >> i) & 1, (x & ((1 << i) - 1)) + ((x >> (i + 1)) << i)

    def reward_matrix(self, h, observation):
        # Known reward query, exposed to the learner independently of decoders.
        return self._latent_game.R[h, self._decode_id(observation)[1]]

    def sample_candidate(self, h, decoder, probabilities, x, joint, rng):
        z = int(rng.random() < probabilities[decoder(x), joint])
        bits = int(rng.integers(self.width))
        bits = (bits & ~(1 << decoder.coordinate)) | (z << decoder.coordinate)
        return (h + 1) * self.width + bits


def coupled_game(horizon=4):
    """Both actions change the transition; each local saddle is interior.

    Each player can influence the next state through the joint action.
    All transition probabilities belong to the denominator-20 grid.
    """
    H = horizon
    p = np.zeros((H - 1, 2, 2, 2, 2))
    good = np.array([[[.85, .25], [.15, .65]], [[.75, .20], [.30, .90]]])
    p[..., 1] = good
    p[..., 0] = 1 - p[..., 1]
    r = np.zeros((H, 2, 2, 2))
    # Recurrent state reward keeps early-stage strategic signals nonvanishing.
    r[:, 1] = 1.0
    return TabularZeroSumMG(p, r, np.array([.5, .5]), 'coupled_coordinate')


def grid_binomial_mle(n0, n1, denominator):
    total = n0 + n1
    if total == 0:
        return 0.0, 0.0
    mean = n1 / total
    candidates = np.unique([np.floor(mean * denominator), np.ceil(mean * denominator)]) / denominator
    best = (-np.inf, 0.0)
    for t in candidates:
        score = (n1 * np.log(t) if n1 and t > 0 else (-np.inf if n1 else 0))
        score += (n0 * np.log1p(-t) if n0 and t < 1 else (-np.inf if n0 else 0))
        if score > best[0]:
            best = (score, t)
    return float(best[1]), float(best[0])


def fit_coordinate_mle(samples, decoders, J, denominator=20):
    x, joint, nxt = np.asarray(samples, dtype=np.int64).T
    best = None
    for decoder in decoders:
        counts = np.zeros((2, J, 2), dtype=int)
        np.add.at(counts, (decoder(x), joint, decoder(nxt)), 1)
        probabilities = np.zeros((2, J))
        score = 0.
        for z in range(2):
            for j in range(J):
                probabilities[z, j], value = grid_binomial_mle(*counts[z, j], denominator)
                score += value
        if best is None or score > best[0] + 1e-12:
            best = (score, decoder, probabilities)
    return best[1], best[2]


def fit_coordinate_pe(x, joint, targets_minus_reward, decoders, J, continuation_bound, tau):
    best = None
    x, joint, y = np.asarray(x), np.asarray(joint), np.asarray(targets_minus_reward)
    for decoder in decoders:
        z = decoder(x)
        sums = np.zeros((2, J)); counts = np.zeros((2, J))
        np.add.at(sums, (z, joint), y); np.add.at(counts, (z, joint), 1)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        # Uniform grid including the exact upper endpoint.
        bins = max(1, int(np.ceil(continuation_bound / tau)))
        step = continuation_bound / bins
        heads = np.clip(np.round(means / step) * step, 0, continuation_bound) if step else np.zeros_like(means)
        risk = np.mean((heads[z, joint] - y) ** 2)
        if best is None or risk < best[0] - 1e-14:
            best = risk, decoder, heads
    return best[1], best[2]


def solve_small_matrix(m):
    # Exact 2 x 2 interior formula, with LP fallback for boundary/degenerate cases.
    if m.shape != (2, 2):
        return solve_matrix_game(m)
    a, b, c, d = m.ravel()
    den = a - b - c + d
    if abs(den) > 1e-12:
        p, q = (d - c) / den, (d - b) / den
        if 0 < p < 1 and 0 < q < 1:
            pi, nu = np.array([p, 1-p]), np.array([q, 1-q])
            return pi, nu, float(pi @ m @ nu)
    return solve_matrix_game(m)


class FittedStage:
    def __init__(self, env, h, decoder, heads):
        self.env, self.h, self.decoder, self.heads = env, h, decoder, heads
        self.cache = {}

    def q(self, x):
        return self.env.reward_matrix(self.h, x) + self.heads[self.decoder(x)].reshape(self.env.A, self.env.B)

    def solve(self, x):
        q = self.q(x)
        key = tuple(q.ravel())
        if key not in self.cache:
            self.cache[key] = solve_small_matrix(q)
        return self.cache[key]


def train_postcover(env, covers, decoders, method, n, seed, denominator=20, tau=1e-4,
                    weights=None, pseudo_draws=1):
    """Sample-split MLE + pseudo PE or real-successor fitted minimax.

    n episodes per buffer and nonterminal stage.  Terminal reward is known.
    MLE/pseudo and real methods use matched PE trajectories under the same seed.
    """
    if method not in ('model', 'real') or pseudo_draws < 1:
        raise ValueError('unknown fitting method or invalid pseudo-draw count')
    start = perf_counter(); initial = env.training_episodes
    def choose(h, rng):
        index = int(rng.integers(len(covers[h]))) if weights is None else int(rng.choice(len(covers[h]), p=weights[h]))
        return covers[h][index]
    buffers, models = [], []
    for h in range(env.H - 1):
        pe_rng = np.random.default_rng(seed + 1009*h)
        mle_rng = np.random.default_rng(seed + 500003 + 1009*h)
        stage = []
        for _ in range(n):
            pol = choose(h, pe_rng)
            joint = int(pe_rng.integers(env.J))
            obs, _, _ = env.rollout(pol, pe_rng, forced_actions={h: joint})
            stage.append((obs[h], joint, obs[h+1]))
        buffers.append(stage)
        if method == 'model':
            mle = []
            for _ in range(n):
                pol = choose(h, mle_rng)
                joint = int(mle_rng.integers(env.J))
                obs, _, _ = env.rollout(pol, mle_rng, forced_actions={h: joint})
                mle.append((obs[h], joint, obs[h+1]))
            models.append(fit_coordinate_mle(mle, decoders, env.J, denominator))
    policies = [None] * env.H
    policies[-1] = FittedStage(env, env.H-1, decoders[0], np.zeros((2, env.J)))
    for h in range(env.H-2, -1, -1):
        xs, js, ys = [], [], []
        rng = np.random.default_rng(seed + 900001 + h)
        for x, j, real_next in buffers[h]:
            if method == 'model':
                value = np.mean([policies[h+1].solve(env.sample_candidate(h, *models[h], x, j, rng))[2]
                                 for _ in range(pseudo_draws)])
            else:
                value = policies[h+1].solve(real_next)[2]
            xs.append(x); js.append(j); ys.append(value)
        decoder, heads = fit_coordinate_pe(xs, js, ys, decoders, env.J, env.H-h-1, tau)
        policies[h] = FittedStage(env, h, decoder, heads)
    diagnostics = {'post_episodes': env.training_episodes-initial, 'post_seconds': perf_counter()-start,
                   'n_per_buffer': n, 'pseudo_draws': pseudo_draws if method == 'model' else 0,
                   'mle_correct_fraction': np.mean([m[0].coordinate == env.true_coordinate for m in models]) if models else np.nan}
    return policies, models, diagnostics


def evaluate_fitted(env, covers, policies, models):
    """Exact finite evaluator.  No returned diagnostic feeds back into training."""
    game = env.evaluate_augmented_game()
    pi = np.zeros((env.H, game.S, env.A)); nu = np.zeros((env.H, game.S, env.B))
    for h in range(env.H):
        for z in range(env.S):
            for nuisance in range(env.nuisance_size):
                x = env.observation_id(h, z, nuisance)
                pi[h, z*env.nuisance_size+nuisance], nu[h, z*env.nuisance_size+nuisance], _ = policies[h].solve(x)
    gap = nash_gap(game, pi, nu)[0]
    return {'true_gap': gap, **env.evaluate_policy_cover(covers)}

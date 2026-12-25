from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from .algorithms import solve_local_matrix, target_reachability_policy
from .core import TabularZeroSumMG, nash_gap


Array = np.ndarray


@dataclass(frozen=True)
class FiniteDecoder:
    """A candidate observation decoder, represented only by its lookup table."""

    lookup: Array
    name: str

    def __call__(self, observation: int | Array) -> int | Array:
        value = self.lookup[np.asarray(observation, dtype=int)]
        return int(value) if np.ndim(value) == 0 else value


@dataclass
class ObservationPolicy:
    """Centralized reward-free policy over observations and joint actions."""

    n_stages: int
    n_joint_actions: int
    selectors: list[Callable[[int], int] | None]
    name: str

    @classmethod
    def uniform(cls, n_stages: int, n_joint_actions: int, name: str = "uniform"):
        return cls(n_stages, n_joint_actions, [None] * n_stages, name)

    def action(self, stage: int, observation: int, rng: np.random.Generator) -> int:
        selector = self.selectors[stage]
        if selector is None:
            return int(rng.integers(self.n_joint_actions))
        return int(selector(observation))

    def action_probabilities(self, stage: int, observation: int) -> Array:
        selector = self.selectors[stage]
        if selector is None:
            return np.ones(self.n_joint_actions) / self.n_joint_actions
        out = np.zeros(self.n_joint_actions)
        out[int(selector(observation))] = 1.0
        return out


class ObservationBlockGame:
    """Disjoint-support Block-MG simulator with nuisance observations.

    ``rollout`` is the only method used by PCE and returns observations and
    rewards, never latent identities.  Methods prefixed by ``evaluate_`` are
    kept out of the training path and are used only for reported diagnostics.
    """

    def __init__(self, latent_game: TabularZeroSumMG, nuisance_size: int = 4):
        if nuisance_size < 2:
            raise ValueError("nuisance_size must be at least two")
        self._latent_game = latent_game
        self.H, self.S = latent_game.H, latent_game.S
        self.A, self.B = latent_game.A, latent_game.B
        self.J = self.A * self.B
        self.nuisance_size = nuisance_size
        self.n_observations = self.H * self.S * nuisance_size
        self.training_episodes = 0

    def observation_id(self, stage: int, latent: int, nuisance: int) -> int:
        return (stage * self.S + latent) * self.nuisance_size + nuisance

    def _decode_id(self, observation: int) -> tuple[int, int, int]:
        block, nuisance = divmod(int(observation), self.nuisance_size)
        stage, latent = divmod(block, self.S)
        return stage, latent, nuisance

    def rollout(
        self,
        policy: ObservationPolicy,
        rng: np.random.Generator,
        forced_actions: dict[int, int] | None = None,
        suffix_selectors: dict[int, Callable[[int], int]] | None = None,
    ) -> tuple[list[int], list[float], list[int]]:
        """Draw one training episode without returning latent states."""

        forced_actions = forced_actions or {}
        suffix_selectors = suffix_selectors or {}
        latent = int(rng.choice(self.S, p=self._latent_game.d0))
        observations: list[int] = []
        rewards: list[float] = []
        actions: list[int] = []
        for h in range(self.H):
            nuisance = int(rng.integers(self.nuisance_size))
            obs = self.observation_id(h, latent, nuisance)
            observations.append(obs)
            if h in forced_actions:
                joint = int(forced_actions[h])
            elif h in suffix_selectors:
                joint = int(suffix_selectors[h](obs))
            else:
                joint = policy.action(h, obs, rng)
            aa, bb = divmod(joint, self.B)
            actions.append(joint)
            rewards.append(float(self._latent_game.R[h, latent, aa, bb]))
            if h < self.H - 1:
                latent = int(rng.choice(self.S, p=self._latent_game.P[h, latent, aa, bb]))
        self.training_episodes += 1
        return observations, rewards, actions

    def true_decoder_lookup(self) -> Array:
        lookup = np.zeros(self.n_observations, dtype=int)
        for obs in range(self.n_observations):
            _, latent, _ = self._decode_id(obs)
            lookup[obs] = latent
        return lookup

    def evaluate_augmented_game(self) -> TabularZeroSumMG:
        """Evaluator-only rich-observation game used for exact Nash gaps."""

        latent_game = self._latent_game
        k, s_aug = self.nuisance_size, self.S * self.nuisance_size
        p = np.zeros((self.H - 1, s_aug, self.A, self.B, s_aug))
        r = np.zeros((self.H, s_aug, self.A, self.B))
        for h in range(self.H):
            for z in range(self.S):
                for nuisance in range(k):
                    x = z * k + nuisance
                    r[h, x] = latent_game.R[h, z]
                    if h < self.H - 1:
                        for z_next in range(self.S):
                            lo, hi = z_next * k, (z_next + 1) * k
                            p[h, x, :, :, lo:hi] = (
                                latent_game.P[h, z, :, :, z_next, None] / k
                            )
        d0 = np.repeat(latent_game.d0 / k, k)
        return TabularZeroSumMG(p, r, d0, f"observed_{latent_game.name}")

    def evaluate_policy_cover(self, covers: Sequence[Sequence[ObservationPolicy]]) -> dict[str, float]:
        """Exact latent coverage diagnostics; never called during training."""

        max_reach = np.zeros((self.H, self.S))
        for h in range(self.H):
            for z in range(self.S):
                _, max_reach[h, z] = target_reachability_policy(self._latent_game, h, z)

        mixture = np.zeros_like(max_reach)
        cover_max = np.zeros_like(max_reach)
        for target_h, stage_cover in enumerate(covers):
            if not stage_cover:
                continue
            occupancies = []
            for policy in stage_cover:
                law = np.repeat(self._latent_game.d0[:, None] / self.nuisance_size,
                                self.nuisance_size, axis=1)
                for h in range(target_h):
                    next_law = np.zeros_like(law)
                    for z in range(self.S):
                        for nuisance in range(self.nuisance_size):
                            obs = self.observation_id(h, z, nuisance)
                            joint_law = policy.action_probabilities(h, obs)
                            for joint, prob in enumerate(joint_law):
                                if prob == 0.0:
                                    continue
                                aa, bb = divmod(joint, self.B)
                                for z_next in range(self.S):
                                    mass = law[z, nuisance] * prob * self._latent_game.P[
                                        h, z, aa, bb, z_next
                                    ]
                                    next_law[z_next] += mass / self.nuisance_size
                    law = next_law
                occupancies.append(law.sum(axis=1))
            stacked = np.asarray(occupancies)
            mixture[target_h] = stacked.mean(axis=0)
            cover_max[target_h] = stacked.max(axis=0)

        mask = max_reach > 1e-9
        ratios = np.divide(mixture, max_reach, out=np.ones_like(mixture), where=mask)
        deficit = np.maximum(max_reach - cover_max, 0.0)
        return {
            "latent_coverage_min_ratio": float(np.min(ratios[mask])),
            "latent_coverage_mean_ratio": float(np.mean(ratios[mask])),
            "policy_cover_max_deficit": float(np.max(deficit[mask])),
        }


def make_decoder_class(
    env: ObservationBlockGame,
    class_size: int,
    seed: int,
) -> list[FiniteDecoder]:
    """Create the true decoder and equally-sized nuisance-dependent distractors."""

    if class_size < 1:
        raise ValueError("class_size must be positive")
    rng = np.random.default_rng(seed)
    decoders = [FiniteDecoder(env.true_decoder_lookup(), "candidate_0")]
    for candidate in range(1, class_size):
        lookup = np.zeros(env.n_observations, dtype=int)
        nuisance_permutations = [rng.permutation(env.S) for _ in range(env.nuisance_size)]
        while all(
            np.array_equal(nuisance_permutations[0], permutation)
            for permutation in nuisance_permutations[1:]
        ):
            nuisance_permutations = [rng.permutation(env.S) for _ in range(env.nuisance_size)]
        for obs in range(env.n_observations):
            _, latent, nuisance = env._decode_id(obs)
            lookup[obs] = nuisance_permutations[nuisance][latent]
        decoders.append(FiniteDecoder(lookup, f"candidate_{candidate}"))
    rng.shuffle(decoders)
    return [FiniteDecoder(d.lookup, f"candidate_{i}") for i, d in enumerate(decoders)]


@dataclass(frozen=True)
class TwoContextPredictor:
    decoder: FiniteDecoder
    table: Array

    def __call__(self, x1: int, x2: int) -> float:
        return float(self.table[self.decoder(x1), self.decoder(x2)])


class FiniteTwoContextOracle:
    """Exact squared-loss ERM over a finite decoder class and tabular heads."""

    def __init__(self, decoders: Sequence[FiniteDecoder], n_states: int):
        self.decoders = list(decoders)
        self.n_states = n_states
        self.calls = 0
        self.selected_indices: list[int] = []

    def fit(self, samples: Sequence[tuple[int, int, float]]) -> TwoContextPredictor:
        if not samples:
            raise ValueError("two-context regression requires samples")
        x1 = np.asarray([row[0] for row in samples], dtype=int)
        x2 = np.asarray([row[1] for row in samples], dtype=int)
        y = np.asarray([row[2] for row in samples], dtype=float)
        best: tuple[float, int, Array] | None = None
        global_mean = float(y.mean())
        for idx, decoder in enumerate(self.decoders):
            z1, z2 = decoder(x1), decoder(x2)
            sums = np.zeros((self.n_states, self.n_states))
            counts = np.zeros_like(sums)
            np.add.at(sums, (z1, z2), y)
            np.add.at(counts, (z1, z2), 1.0)
            table = np.full_like(sums, global_mean)
            seen = counts > 0
            table[seen] = sums[seen] / counts[seen]
            predictions = table[z1, z2]
            risk = float(np.mean((predictions - y) ** 2))
            candidate_fit = (risk, idx, table)
            if best is None or candidate_fit[0] < best[0] - 1e-14:
                best = candidate_fit
        assert best is not None
        self.calls += 1
        self.selected_indices.append(best[1])
        return TwoContextPredictor(self.decoders[best[1]], best[2])

    def one_two_fit(
        self,
        samples: Sequence[tuple[int, float]],
        fixed_observation: int,
    ) -> Callable[[int], float]:
        """Algorithm 10 (OneTwo): hold the second context fixed."""

        predictor = self.fit([(x, fixed_observation, y) for x, y in samples])
        return lambda x, pred=predictor, fixed=fixed_observation: pred(x, fixed)


def _sample_rollin_policy(
    cover: Sequence[ObservationPolicy],
    backup: Sequence[ObservationPolicy],
    rng: np.random.Generator,
) -> ObservationPolicy:
    if backup and rng.random() < 0.5:
        return backup[int(rng.integers(len(backup)))]
    return cover[int(rng.integers(len(cover)))]


def _psdp(
    env: ObservationBlockGame,
    target_stage: int,
    oracle: FiniteTwoContextOracle,
    reward: Callable[[int], float],
    covers: Sequence[Sequence[ObservationPolicy]],
    backup: Sequence[ObservationPolicy],
    n_regression: int,
    rng: np.random.Generator,
    policy_name: str,
) -> ObservationPolicy:
    """Algorithm 7 using the literal OneTwo reduction for each Q fit."""

    selectors: list[Callable[[int], int] | None] = [None] * env.H
    fixed_observation = 0
    for h in range(target_stage, -1, -1):
        q_predictors: list[Callable[[int], float]] = []
        for joint in range(env.J):
            samples: list[tuple[int, float]] = []
            for _ in range(n_regression):
                rollin = _sample_rollin_policy(covers[h], backup, rng)
                suffix = {stage: selector for stage, selector in enumerate(selectors)
                          if h < stage <= target_stage and selector is not None}
                observations, _, _ = env.rollout(
                    rollin, rng, forced_actions={h: joint}, suffix_selectors=suffix
                )
                probability = float(np.clip(reward(observations[target_stage + 1]), 0.0, 1.0))
                label = float(rng.random() < probability)
                samples.append((observations[h], label))
            q_predictors.append(oracle.one_two_fit(samples, fixed_observation))
        selectors[h] = lambda x, predictors=tuple(q_predictors): int(
            np.argmax([predictor(x) for predictor in predictors])
        )
    return ObservationPolicy(env.H, env.J, selectors, policy_name)


def _epce(
    env: ObservationBlockGame,
    stage: int,
    oracle: FiniteTwoContextOracle,
    covers: Sequence[Sequence[ObservationPolicy]],
    backup: Sequence[ObservationPolicy],
    n_centers: int,
    n_tests: int,
    n_regression: int,
    gamma: float,
    gamma_prime: float,
    rng: np.random.Generator,
    round_index: int,
) -> list[ObservationPolicy]:
    """Algorithm 2 (EPCE), with every sampling line kept explicit."""

    predictors: list[TwoContextPredictor] = []
    for joint in range(env.J):
        dataset: list[tuple[int, int, float]] = []
        for _ in range(n_regression):
            first_policy = _sample_rollin_policy(covers[stage], backup, rng)
            first_obs, _, _ = env.rollout(first_policy, rng, forced_actions={stage: joint})
            second_policy = _sample_rollin_policy(covers[stage], backup, rng)
            random_joint = int(rng.integers(env.J))
            second_obs, _, _ = env.rollout(
                second_policy, rng, forced_actions={stage: random_joint}
            )
            label = int(rng.random() < 0.5)
            x_next = first_obs[stage + 1] if label else second_obs[stage + 1]
            dataset.append((first_obs[stage], x_next, float(label)))
        predictors.append(oracle.fit(dataset))

    test_observations = []
    for _ in range(n_tests):
        policy = _sample_rollin_policy(covers[stage], backup, rng)
        observations, _, _ = env.rollout(policy, rng)
        test_observations.append(observations[stage])

    candidate_centers = []
    for _ in range(n_centers):
        policy = _sample_rollin_policy(covers[stage], backup, rng)
        observations, _, _ = env.rollout(
            policy, rng, forced_actions={stage: int(rng.integers(env.J))}
        )
        candidate_centers.append(observations[stage + 1])

    # The max over repeated test decoder labels is unchanged by deduplication.
    test_labels = [np.unique(pred.decoder(np.asarray(test_observations))) for pred in predictors]
    embeddings = {}
    def embedding(x):
        if x not in embeddings:
            embeddings[x] = np.concatenate([pred.table[labels, pred.decoder(x)]
                                             for pred, labels in zip(predictors, test_labels)])
        return embeddings[x]
    def distance(x: int, center: int) -> float:
        return float(np.max(np.abs(embedding(x) - embedding(center))))

    cover_next: list[ObservationPolicy] = []
    cluster_centers: list[int] = []
    for center_index, center in enumerate(candidate_centers):
        if all(distance(center, previous) > gamma_prime for previous in cluster_centers):
            reward = lambda x, c=center: max(0.0, 1.0 - distance(x, c) / gamma)
            policy = _psdp(
                env,
                stage,
                oracle,
                reward,
                covers,
                backup,
                n_regression,
                rng,
                f"pce_r{round_index}_h{stage + 1}_c{center_index}",
            )
            cover_next.append(policy)
            cluster_centers.append(center)
    return cover_next


def run_pce(
    env: ObservationBlockGame,
    decoders: Sequence[FiniteDecoder],
    rng: np.random.Generator,
    n_regression: int,
    n_tests: int,
    n_centers: int,
    gamma: float = 0.20,
    gamma_prime: float = 0.80,
    rounds: int | None = None,
) -> tuple[list[list[ObservationPolicy]], dict[str, object]]:
    """Algorithm 1 PCE with practical, explicitly reported sample counts."""

    start_episodes = env.training_episodes
    oracle = FiniteTwoContextOracle(decoders, env.S)
    n_rounds = rounds if rounds is not None else env.S * env.H
    backup: list[ObservationPolicy] = []
    accepted_by_stage: list[list[ObservationPolicy]] = [[] for _ in range(env.H)]
    all_cover_sizes = []
    start = perf_counter()
    for round_index in range(n_rounds):
        uniform = ObservationPolicy.uniform(env.H, env.J, f"uniform_r{round_index}")
        covers: list[list[ObservationPolicy]] = [[uniform]] + [[] for _ in range(env.H - 1)]
        for stage in range(env.H - 1):
            covers[stage + 1] = _epce(
                env,
                stage,
                oracle,
                covers,
                backup,
                n_centers,
                n_tests,
                n_regression,
                gamma,
                gamma_prime,
                rng,
                round_index,
            )
            if not covers[stage + 1]:
                covers[stage + 1] = [uniform]
        all_cover_sizes.extend(len(stage_cover) for stage_cover in covers)
        for h, stage_cover in enumerate(covers):
            if len(stage_cover) <= env.S:
                accepted_by_stage[h].extend(stage_cover)
                backup.extend(stage_cover)
    elapsed = perf_counter() - start
    diagnostics = {
        "pce_seconds": elapsed,
        "pce_episodes": float(env.training_episodes - start_episodes),
        "pce_oracle_calls": float(oracle.calls),
        "pce_cover_size_max": float(max(map(len, accepted_by_stage))),
        "pce_epce_cover_size_max": float(max(all_cover_sizes)),
        "pce_rounds": float(n_rounds),
        "pce_valid_cover": float(all(accepted_by_stage)),
        # Returned for an evaluator-side audit. PCE itself never compares any
        # candidate with the true decoder.
        "pce_selected_decoder_indices": tuple(oracle.selected_indices),
    }
    return accepted_by_stage, diagnostics


def oracle_policy_covers(env: ObservationBlockGame) -> list[list[ObservationPolicy]]:
    """Privileged latent cover used only as a comparison baseline."""

    covers: list[list[ObservationPolicy]] = []
    true_lookup = env.true_decoder_lookup()
    for h in range(env.H):
        stage_cover = []
        for z in range(env.S):
            omega, reach = target_reachability_policy(env._latent_game, h, z)
            if reach <= 1e-10:
                continue
            selectors: list[Callable[[int], int] | None] = []
            for stage in range(env.H):
                selectors.append(
                    lambda x, t=stage, plan=omega, lookup=true_lookup: int(plan[t, lookup[x]])
                )
            stage_cover.append(ObservationPolicy(env.H, env.J, selectors, f"oracle_h{h}_z{z}"))
        covers.append(stage_cover)
    return covers


def uniform_policy_covers(env: ObservationBlockGame) -> list[list[ObservationPolicy]]:
    return [[ObservationPolicy.uniform(env.H, env.J, f"uniform_h{h}")] for h in range(env.H)]


def _collect_postcover_samples(
    env: ObservationBlockGame,
    covers: Sequence[Sequence[ObservationPolicy]],
    n_mle: int,
    n_pe: int,
    rng_mle: np.random.Generator,
    rng_pe: np.random.Generator,
):
    mle_samples: list[list[tuple[int, int, int]]] = [[] for _ in range(env.H - 1)]
    pe_samples: list[list[tuple[int, int, float]]] = [[] for _ in range(env.H)]
    for h in range(env.H):
        if h < env.H - 1:
            for _ in range(n_mle):
                policy = covers[h][int(rng_mle.integers(len(covers[h])))]
                joint = int(rng_mle.integers(env.J))
                observations, _, _ = env.rollout(policy, rng_mle, forced_actions={h: joint})
                mle_samples[h].append((observations[h], joint, observations[h + 1]))
        for _ in range(n_pe):
            policy = covers[h][int(rng_pe.integers(len(covers[h])))]
            joint = int(rng_pe.integers(env.J))
            observations, rewards, _ = env.rollout(policy, rng_pe, forced_actions={h: joint})
            pe_samples[h].append((observations[h], joint, rewards[h]))
    return mle_samples, pe_samples


def _fit_observation_mle(
    env: ObservationBlockGame,
    decoders: Sequence[FiniteDecoder],
    samples: Sequence[Sequence[tuple[int, int, int]]],
    alpha: float = 0.5,
) -> tuple[FiniteDecoder, Array, float]:
    best = None
    for decoder_index, decoder in enumerate(decoders):
        counts = np.full((env.H - 1, env.S, env.J, env.S), alpha)
        for h, stage_samples in enumerate(samples):
            if not stage_samples:
                continue
            x = np.asarray([row[0] for row in stage_samples])
            joint = np.asarray([row[1] for row in stage_samples])
            x_next = np.asarray([row[2] for row in stage_samples])
            np.add.at(counts[h], (decoder(x), joint, decoder(x_next)), 1.0)
        kernel = counts / counts.sum(axis=-1, keepdims=True)
        nll = 0.0
        n_obs = 0
        for h, stage_samples in enumerate(samples):
            for x, joint, x_next in stage_samples:
                probability = kernel[h, decoder(x), joint, decoder(x_next)] / env.nuisance_size
                nll -= np.log(max(probability, 1e-300))
                n_obs += 1
        score = nll / max(n_obs, 1)
        if best is None or score < best[0] - 1e-14:
            best = (score, decoder_index, kernel)
    assert best is not None
    return decoders[best[1]], best[2], float(best[0])


def postcover_pe_observation(
    env: ObservationBlockGame,
    covers: Sequence[Sequence[ObservationPolicy]],
    decoders: Sequence[FiniteDecoder],
    n_mle: int,
    n_pe: int,
    rng_mle: np.random.Generator,
    rng_pe: np.random.Generator,
    rng_model: np.random.Generator,
) -> dict[str, float]:
    """Identical observation-level proper-MLE/average-PE solver for all covers."""

    start_episodes = env.training_episodes
    collect_start = perf_counter()
    mle_samples, pe_samples = _collect_postcover_samples(
        env, covers, n_mle, n_pe, rng_mle, rng_pe
    )
    collect_seconds = perf_counter() - collect_start
    mle_start = perf_counter()
    decoder, p_hat, mle_nll = _fit_observation_mle(env, decoders, mle_samples)
    mle_seconds = perf_counter() - mle_start

    pe_start = perf_counter()
    pi = np.zeros((env.H, env.S, env.A))
    nu = np.zeros((env.H, env.S, env.B))
    value = np.zeros((env.H + 1, env.S))
    for h in range(env.H - 1, -1, -1):
        sums = np.zeros((env.S, env.J))
        counts = np.zeros_like(sums)
        for observation, joint, reward in pe_samples[h]:
            z = decoder(observation)
            target = reward
            if h < env.H - 1:
                z_next = int(rng_model.choice(env.S, p=p_hat[h, z, joint]))
                target += value[h + 1, z_next]
            sums[z, joint] += target
            counts[z, joint] += 1.0
        q_flat = np.zeros_like(sums)
        seen = counts > 0
        q_flat[seen] = sums[seen] / counts[seen]
        q = q_flat.reshape(env.S, env.A, env.B)
        for z in range(env.S):
            pi[h, z], nu[h, z], value[h, z], _, _ = solve_local_matrix(q[z], "lp", 1)
    pe_seconds = perf_counter() - pe_start

    augmented = env.evaluate_augmented_game()
    pi_aug = np.zeros((env.H, env.S * env.nuisance_size, env.A))
    nu_aug = np.zeros((env.H, env.S * env.nuisance_size, env.B))
    for h in range(env.H):
        for true_z in range(env.S):
            for nuisance in range(env.nuisance_size):
                obs = env.observation_id(h, true_z, nuisance)
                augmented_state = true_z * env.nuisance_size + nuisance
                pi_aug[h, augmented_state] = pi[h, decoder(obs)]
                nu_aug[h, augmented_state] = nu[h, decoder(obs)]
    gap, upper, lower = nash_gap(augmented, pi_aug, nu_aug)
    true_decoder = np.array_equal(decoder.lookup, env.true_decoder_lookup())
    return {
        "final_nash_gap": gap,
        "br_upper": upper,
        "br_lower": lower,
        "postcover_decoder_correct": float(true_decoder),
        "postcover_mle_nll": mle_nll,
        "postcover_collect_seconds": collect_seconds,
        "postcover_mle_seconds": mle_seconds,
        "postcover_pe_seconds": pe_seconds,
        "postcover_total_seconds": collect_seconds + mle_seconds + pe_seconds,
        "postcover_episodes": float(env.training_episodes - start_episodes),
    }

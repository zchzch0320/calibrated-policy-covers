import numpy as np

from acmg_experiments.algorithms import (
    backward_average_pe,
    latent_oracle_cover,
    proposition26_sequence_audit,
    uniform_occupancy,
    with_kernel,
)
from acmg_experiments.core import nash_gap, solve_matrix_game, unilateral_model_errors
from acmg_experiments.envs import (
    deep_coverage_trap_game,
    layered_block_game,
    occupancy_switch_game,
    sharp_bridge_game,
)
from acmg_experiments.pce import (
    ObservationBlockGame,
    make_decoder_class,
    postcover_pe_observation,
    run_pce,
)


def test_matrix_game_matching_pennies():
    pi, nu, value = solve_matrix_game(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(pi, [0.5, 0.5], atol=1e-7)
    assert np.allclose(nu, [0.5, 0.5], atol=1e-7)
    assert abs(value - 0.5) < 1e-7


def test_sharp_bridge_equality():
    game, p_hat = sharp_bridge_game()
    pi = np.zeros((game.H, game.S, game.A))
    nu = np.zeros((game.H, game.S, game.B))
    pi[..., 0] = 1.0
    nu[..., 0] = 1.0
    true_gap = nash_gap(game, pi, nu)[0]
    learned_gap = nash_gap(with_kernel(game, p_hat), pi, nu)[0]
    ep, em, _ = unilateral_model_errors(game, p_hat, pi, nu)
    assert np.isclose(true_gap, 1.0)
    assert np.isclose(learned_gap, 0.0)
    assert np.isclose(ep, 0.5)
    assert np.isclose(em, 0.5)
    assert np.isclose(true_gap, learned_gap + ep + em)


def test_backward_pe_returns_policies():
    game = layered_block_game(0, h=3, s=3, a=2, b=2, p_rare=0.2)
    rho, _ = latent_oracle_cover(game)
    pi, nu, _, _, _ = backward_average_pe(
        game, game.P, rho, n_per_stage=2000, matrix_iterations=512, rng=np.random.default_rng(0)
    )
    assert np.allclose(pi.sum(axis=-1), 1.0)
    assert np.allclose(nu.sum(axis=-1), 1.0)
    assert nash_gap(game, pi, nu)[0] < 0.5


def test_local_lp_control_has_zero_matrix_residual():
    game = deep_coverage_trap_game(h=4, a=2, b=2)
    rho, _ = latent_oracle_cover(game)
    _, _, _, _, diag = backward_average_pe(
        game,
        game.P,
        rho,
        n_per_stage=4000,
        matrix_iterations=1,
        rng=np.random.default_rng(5),
        matrix_solver="lp",
    )
    assert diag["matrix_delta_plus_max"] < 1e-8
    assert diag["matrix_delta_minus_max"] < 1e-8


def test_deep_trap_separates_oracle_and_uniform_reach():
    game = deep_coverage_trap_game(h=8, a=3, b=3, survival=0.98, leak=1e-4)
    rho_cover, _ = latent_oracle_cover(game)
    rho_uniform = uniform_occupancy(game)
    cover_mass = rho_cover[-1, :2].sum()
    uniform_mass = rho_uniform[-1, :2].sum()
    assert cover_mass > 0.25
    assert cover_mass / uniform_mass > 100.0


def test_proposition26_audit_uses_policy_sequence():
    for gamma in (0.0, 0.4, 1.0):
        audit = proposition26_sequence_audit(occupancy_switch_game(gamma), rounds=32)
        assert audit["statewise_regret_per_round"] < 1e-12
        assert np.isclose(audit["dynamic_regret_per_round"], gamma)
        assert np.isclose(audit["xi_h"], gamma)
        assert np.isclose(audit["kappa_state"], 1.0 + gamma)
        assert audit["local_vector_balance_error"] < 1e-12
        assert audit["occupancy_simplex_error"] < 1e-12


def test_observation_block_supports_are_disjoint_with_nuisance():
    env = ObservationBlockGame(deep_coverage_trap_game(h=3, a=2, b=2), nuisance_size=3)
    true_decoder = env.true_decoder_lookup()
    supports = []
    for latent in range(env.S):
        support = {
            env.observation_id(stage, latent, nuisance)
            for stage in range(env.H)
            for nuisance in range(env.nuisance_size)
        }
        supports.append(support)
        assert all(true_decoder[observation] == latent for observation in support)
    assert all(supports[i].isdisjoint(supports[j]) for i in range(env.S) for j in range(i))


def test_small_pce_runs_observation_only_end_to_end():
    env = ObservationBlockGame(deep_coverage_trap_game(h=3, a=2, b=2), nuisance_size=2)
    decoders = make_decoder_class(env, class_size=2, seed=7)
    covers, diagnostics = run_pce(
        env,
        decoders,
        np.random.default_rng(9),
        n_regression=12,
        n_tests=6,
        n_centers=8,
        gamma_prime=1.01,
        rounds=1,
    )
    assert len(covers) == env.H
    assert all(covers_at_stage for covers_at_stage in covers)
    assert diagnostics["pce_oracle_calls"] > 0
    result = postcover_pe_observation(
        env,
        covers,
        decoders,
        n_mle=64,
        n_pe=64,
        rng_mle=np.random.default_rng(10),
        rng_pe=np.random.default_rng(11),
        rng_model=np.random.default_rng(12),
    )
    assert np.isfinite(result["final_nash_gap"])
    assert result["postcover_episodes"] == (env.H - 1) * 64 + env.H * 64


def test_signed_reward_bridge_uses_reward_span():
    from dataclasses import replace
    from acmg_experiments.core import reward_span_bound
    unit, p_hat = sharp_bridge_game()
    rewards = unit.R.copy()
    rewards[-1] = 2.0 * rewards[-1] - 1.0
    signed = replace(unit, R=rewards)
    pi = np.zeros((unit.H, unit.S, unit.A)); pi[..., 0] = 1.0
    nu = np.zeros((unit.H, unit.S, unit.B)); nu[..., 0] = 1.0
    true_gap = nash_gap(signed, pi, nu)[0]
    learned_gap = nash_gap(with_kernel(signed, p_hat), pi, nu)[0]
    ep, em, _ = unilateral_model_errors(signed, p_hat, pi, nu)
    assert reward_span_bound(signed) == 2.0
    assert np.isclose(true_gap, 2.0)
    assert np.isclose(true_gap, learned_gap + ep + em)
    assert true_gap > learned_gap + (ep + em) / 2.0
    assert np.isclose(nash_gap(unit, pi, nu)[0], true_gap / 2.0)

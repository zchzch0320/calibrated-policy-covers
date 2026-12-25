import csv,json
import numpy as np
from noisy_bottleneck_study import make_bottleneck,structural_diagnostics,TerminalTask,run_case
from acmg_experiments.core import backward_nash,TabularZeroSumMG
from acmg_experiments.pce import uniform_policy_covers
from acmg_experiments.calibration_study import collect_histograms,fit_histograms,evaluate_responses
from mechanism_study import exact_population,alignment_metrics


def test_bottleneck_closed_form_and_response_relevance():
    for H,A in [(6,2),(10,2),(6,4),(10,4)]:
        for seed in [7,19]:
            env,_=make_bottleneck(H,A,seed);d=structural_diagnostics(env)
            assert d['min_terminal_label_variance']>=.0651-1e-12
            assert d['gate_value']>d['uniform_retention']
            assert d['critical_equilibrium_mass'][0]>d['stages'][-1]['uniform_law'][1]
            reward=np.zeros_like(env._latent_game.R);reward[-1,1]=1
            game=TabularZeroSumMG(env._latent_game.P,reward,env._latent_game.d0)
            pi,nu,_,_,_=backward_nash(game)
            assert pi[-2].min()>0 and nu[-2].min()>0
            assert np.max(np.abs(pi[-2]-1/A))>1e-3


def test_uniform_sampling_matches_observation_distribution():
    env,ds=make_bottleneck(6,4,13);covers=uniform_policy_covers(env)
    xs,_=env.rollout_batch(covers[0],np.zeros(50000,dtype=int),np.random.default_rng(44))
    truth=next(d for d in ds if d.coordinate==env.true_coordinate)
    law=env._latent_game.d0.copy()
    for h in range(env.H):
        empirical=np.bincount(truth(xs[:,h]),minlength=4)/len(xs)
        assert np.max(np.abs(empirical-law))<.012
        if h<env.H-1:law=np.einsum('s,sabz->z',law,env._latent_game.P[h])/env.J
    assert env.training_episodes==50000


def test_all_states_carry_terminal_fitting_error():
    env,ds=make_bottleneck(3,4,23);covers=uniform_policy_covers(env)
    matrices,_,_=exact_population(env,covers,ds);mixtures=[d[:,0] for d in matrices]
    hist,_=collect_histograms(env,covers,[np.ones(1)]*3,[600],97)
    for task in range(4):
        view=TerminalTask(env,task);fit,_=fit_histograms(view,ds,hist[600])
        result=evaluate_responses(view,fit,mixtures);alignment=alignment_metrics(view,fit,mixtures)
        residual=np.array(alignment[-1]['plus']['state_residual'])+alignment[-1]['minus']['state_residual']
        assert np.all(residual>1e-8)
        assert result['true_gap']<=result['certificate']+1e-8
        assert np.isclose(residual.sum(),result['plus_by_stage'][-2]+result['minus_by_stage'][-2])


def test_complete_budget_ledger_in_full_smoke(tmp_path):
    result=run_case((3,4,901,str(tmp_path),True))
    with (tmp_path/result['case']/'results.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==96
    for multiplier in [1.25,2.,5.]:
        selected=[r for r in rows if float(r['budget_multiplier'])==multiplier]
        assert len({r['budget'] for r in selected})==1
    for r in rows:
        used=sum(int(r[k]) for k in ['provider_episodes','calibration_episodes','fitting_episodes'])
        assert used==int(r['total_episodes'])
        assert 0<=int(r['budget'])-used<2
        if r['method']=='uniform_actions':
            assert int(r['provider_episodes'])==int(r['calibration_episodes'])==0
        elif r['method']=='equal':assert int(r['calibration_episodes'])==0

import numpy as np
from mechanism_study import exact_population, stable_weights, restore_covers, alignment_metrics, population_lp
from acmg_experiments.shared_tasks import make_case, PublicTask, compact_covers
from acmg_experiments.pce import run_pce, uniform_policy_covers
from acmg_experiments.mixture import evaluate_weighted_cover, solve_frequency_mixture
from acmg_experiments.mixture_baselines import empirical_objective
from acmg_experiments.calibration_study import collect_histograms, fit_histograms, evaluate_responses


def test_population_propagation_matches_independent_evaluator_and_restoration():
    for family,S,leak in [('lock',2,0.),('branch',4,.2)]:
        env,ds=make_case(family,3,S,leak,9)
        original,_=run_pce(env,ds,np.random.default_rng(21),3,2,2,.15,.4,rounds=1)
        uniform=uniform_policy_covers(env)
        original=[c if c else uniform[h] for h,c in enumerate(original)]
        encoded,_=compact_covers(original);covers=restore_covers(encoded)
        weights=[np.ones(len(c))/len(c) for c in covers]
        reference=evaluate_weighted_cover(env,original,weights)
        matrices,tables,reaches=exact_population(env,covers,ds)
        for h,record in enumerate(reference['weighted_cover_stages']):
            assert np.allclose(matrices[h],record['cover_occupancies'])
            assert np.allclose(reaches[h],record['max_reach'])
            if tables[h] is not None:
                k=next(i for i,d in enumerate(ds) if d.coordinate==env.true_coordinate)
                assert np.allclose(tables[h][k*S:(k+1)*S],matrices[h])
                optimal=population_lp(tables[h])
                assert empirical_objective(tables[h],optimal,0.)>=empirical_objective(tables[h],weights[h],0.)-1e-8


def test_observable_blend_retains_score_and_is_maximal():
    rng=np.random.default_rng(41)
    for states in [2,4]:
        d=rng.dirichlet(np.ones(states),size=17).T
        lp,_=solve_frequency_mixture(d,.005);w,gamma=stable_weights(d,lp)
        target=.99*empirical_objective(d,lp,.005)
        assert empirical_objective(d,w,.005)>=target-1e-8
        assert np.isclose(w.sum(),1.) and w.min()>=0
        if gamma<1-1e-6:
            test_gamma=gamma+1e-6
            test=(1-test_gamma)*lp+test_gamma*np.ones(17)/17
            assert empirical_objective(d,test,.005)<target


def test_chi_transfer_matches_response_residuals():
    env,ds=make_case('branch',3,4,.2,9);covers=uniform_policy_covers(env)
    matrices,_,_=exact_population(env,covers,ds);mixtures=[d[:,0] for d in matrices]
    hist,_=collect_histograms(env,covers,[np.ones(1)]*3,[200],71)
    view=PublicTask(env,4);fit,_=fit_histograms(view,ds,hist[200])
    reference=evaluate_responses(view,fit,mixtures);diagnostic=alignment_metrics(view,fit,mixtures)
    assert np.isclose(sum(s['plus']['residual']+s['minus']['residual'] for s in diagnostic),reference['br_residual_sum'])
    for s in diagnostic:
        for sign in ['plus','minus']:
            assert s[sign]['residual']<=s[sign]['chi_bound']+1e-10
            assert np.isclose(sum(s[sign]['state_residual']),s[sign]['residual'])


def test_uniform_branch_closed_form_and_lock_optimum():
    for leak in [.02,.2,.7]:
        for seed in [0,7,31]:
            env,_=make_case('branch',8,4,leak,seed)
            law=env._latent_game.d0.copy()
            stationary=np.array([23-6*leak-leak**2,13+2*leak+leak**2,4*(3+leak),16])/64
            for h in range(7):
                law=np.einsum('s,sabz->z',law,env._latent_game.P[h])/4
                expected=np.array([(3-leak)/8,(3+leak)/16,(3+leak)/16,.25]) if h==0 else stationary
                assert np.allclose(law,expected)
                assert law.min()>=(3+leak)/16-1e-12
    d=np.array([[1.,.5],[0.,.5]])
    w=population_lp(d)
    assert np.allclose(d@w,[2/3,1/3])

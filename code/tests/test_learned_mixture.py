import itertools
import numpy as np
from acmg_experiments.mixture import solve_frequency_mixture, calibrate_mixtures
from acmg_experiments.coupled_lock import CoupledLockGame, TerminalCoordinateDecoder, coupled_lock, analytic_lock
from acmg_experiments.coordinate import train_postcover, evaluate_fitted
from acmg_experiments.pce import uniform_policy_covers
from acmg_experiments.core import backward_nash, nash_gap


def test_lp_true_coverage_survives_relative_additive_frequency_errors():
    rng=np.random.default_rng(774)
    eta=.02; R=2; beta=eta/(64*R)
    for _ in range(100):
        d1=rng.uniform(0,1,size=15)
        true=np.r_[d1[None,:],1-d1[None,:],np.full((6,15),.5)]
        noisy=np.clip(true+rng.uniform(-1,1,size=true.shape)*(true/8+beta),0,1)
        w,info=solve_frequency_mixture(noisy,beta)
        assert info['t']>=7/(9*R)-1e-8
        reach=true[:2].max(axis=1)
        assert np.all((true[:2]@w)[reach>=2*eta]>=reach[reach>=2*eta]/(4*R)-1e-8)


def test_lock_uniform_gap_and_equilibrium_match_analytic_formulas():
    for h in [3,6,10]:
        game=coupled_lock(h,901)
        pi,nu,value,_,_=backward_nash(game)
        result=analytic_lock(h)
        assert np.all(pi[:-1,1]>0) and np.all(nu[:-1,1]>0)
        assert np.isclose(value,result['equilibrium_value'])
        uniform=np.ones((h,2,2))/2
        assert np.isclose(nash_gap(game,uniform,uniform)[0],result['uniform_pair_gap'])


def test_public_reward_cannot_query_hidden_coordinate_even_at_terminal():
    h,p=4,3
    envs=[CoupledLockGame(coupled_lock(h),p,i) for i in range(p)]
    for stage,x in itertools.product(range(h),range(1 << p)):
        queries=[env.reward_matrix(stage,stage*(1 << p)+x) for env in envs]
        assert all(np.array_equal(queries[0],q) for q in queries)
        if stage<h-1: assert not queries[0].any()
    for env in envs:
        decoder=TerminalCoordinateDecoder(env.true_coordinate,p,h,'test')
        for stage,z,k in itertools.product(range(h),range(2),range(1 << (p-1))):
            x=env.observation_id(stage,z,k)
            assert env._decode_id(x)==(stage,z,k)
            assert decoder(x)==z


def test_calibration_uses_only_observations_and_charges_all_episodes():
    env=CoupledLockGame(coupled_lock(4),3,2)
    ds=[TerminalCoordinateDecoder(i,3,4,str(i)) for i in range(3)]
    covers=uniform_policy_covers(env)
    class Access:
        H=4; S=2
        @property
        def training_episodes(self): return env.training_episodes
        def rollout(self,policy,rng):
            x,_,a=env.rollout(policy,rng)
            return x,None,a
    weights,info=calibrate_mixtures(Access(),covers,ds,16,.01,123)
    assert info['calibration_episodes']==32
    assert all(np.isclose(w.sum(),1) for w in weights)


def test_terminal_decoder_model_and_real_training_with_weighted_rollins():
    env=CoupledLockGame(coupled_lock(4),3,2)
    ds=[TerminalCoordinateDecoder(i,3,4,str(i)) for i in range(3)]
    covers=uniform_policy_covers(env); weights=[np.array([1.]) for _ in covers]
    for method in ['model','real']:
        policies,models,stats=train_postcover(env,covers,ds,method,64,32,denominator=4,
                                             weights=weights,pseudo_draws=4)
        assert stats['post_episodes']==3*64*(2 if method=='model' else 1)
        result=evaluate_fitted(env,covers,policies,models)
        assert 0<=result['true_gap']<=1


def test_library_simulator_and_distinct_behaviors():
    from acmg_experiments.library_game import LibraryGame,library_latent,make_library
    library=make_library(32)
    assert len(set(p.entry_probability for p in library))==32
    assert np.mean([p.entry_probability for p in library])<=2/32
    for theta in [-1,1]:
        env=LibraryGame(library_latent(theta),4,2)
        _,_,value,_,_=backward_nash(env._latent_game)
        assert np.isclose(value,.54)
        x,j,y=env.collect_library_observations(library,np.ones(32)/32,50000,np.random.default_rng(453))
        decoded=(x >> 2)&1
        assert abs(np.mean(decoded)-np.mean([p.entry_probability for p in library]))<.003
        for action in range(8):
            mask=(decoded==1)&(j==action)
            target=env._latent_game.P[1,1,action//2,action%2,1]
            assert abs(y[mask].mean()-target)<.12
        assert env.training_episodes==50000

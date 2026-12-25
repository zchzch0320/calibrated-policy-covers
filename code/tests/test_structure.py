import numpy as np
from acmg_experiments.mixture import solve_frequency_mixture
from acmg_experiments.mixture_baselines import frequency_weights,empirical_objective


def test_population_event_lp_equals_latent_lp_with_arbitrary_common_emissions():
    rng=np.random.default_rng(9910)
    for s,m in [(2,9),(3,12),(5,4)]:
        for _ in range(10):
            occupancy=rng.dirichlet(np.ones(s),size=m).T
            events=[occupancy]
            for _ in range(6):
                emission_events=rng.dirichlet(np.ones(s),size=s).T
                events.append(emission_events@occupancy)
            d=np.concatenate(events)
            w,info=solve_frequency_mixture(d,1e-10)
            _,latent=solve_frequency_mixture(occupancy,1e-10)
            assert abs(info['t']-latent['t'])<1e-7
            assert info['t']>=1/min(m,s)-1e-7
            selected=occupancy.argmax(axis=1)
            witness=np.bincount(selected,minlength=m)/s
            assert np.all(d@witness>=d.max(axis=1)/s-1e-12)


def test_minimum_size_bound_is_tight_on_disjoint_states():
    for s in [2,3,7]:
        _,info=solve_frequency_mixture(np.eye(s),1e-10)
        assert abs(info['t']-1/s)<1e-7


def test_greedy_uses_same_objective_and_keeps_uniform_initialization():
    rng=np.random.default_rng(337)
    for _ in range(10):
        d=rng.random((12,27)); beta=.005
        lp=frequency_weights(d,'lp',beta)
        greedy=frequency_weights(d,'greedy',beta)
        uniform=np.ones(27)/27
        assert empirical_objective(d,greedy,beta)>=empirical_objective(d,uniform,beta)-1e-12
        assert empirical_objective(d,lp,beta)>=empirical_objective(d,greedy,beta)-1e-7
        for name in ['event_max','event_subset','greedy','equal']:
            w=frequency_weights(d,name,beta)
            assert np.min(w)>=0 and np.isclose(w.sum(),1)


def test_unknown_entrance_is_in_environment_not_policy_metadata():
    from acmg_experiments.unknown_library import UnknownEntrySimulator,calibrate_unknown
    from acmg_experiments.coupled_lock import TerminalCoordinateDecoder
    ds=[TerminalCoordinateDecoder(i,4,3,str(i)) for i in range(4)]
    env=UnknownEntrySimulator(8,4,5,2,1)
    d,returns,record=calibrate_unknown(lambda roots,rng:env.sample(roots,rng),8,ds,64,225)
    assert env.training_episodes==512 and record['calibration_episodes']==512
    assert returns[5]>0 and np.count_nonzero(returns)==1
    assert np.array_equal(d[5],np.eye(8)[5])
    # Identical public action labels can have different coverage across instances.
    other=UnknownEntrySimulator(8,4,1,2,1)
    x,_,_=other.sample(np.full(128,5),np.random.default_rng(221))
    assert not ds[2](x).any()


def test_unknown_simulator_distribution_and_exact_gap():
    from acmg_experiments.unknown_library import UnknownEntrySimulator
    from acmg_experiments.coupled_lock import TerminalCoordinateDecoder
    for theta in [-1,1]:
        env=UnknownEntrySimulator(8,4,5,2,theta)
        x,j,y=env.sample(np.full(40000,5),np.random.default_rng(132))
        decoder=TerminalCoordinateDecoder(2,4,3,'test')
        assert decoder(x).all()
        d,u=np.divmod(np.arange(4),2)
        q=.5+theta*.04*(-1.)**d[:,None]+.125*(-1.)**(u[:,None]+np.arange(2)[None,:])
        heads=np.stack([np.zeros(8),q.ravel()])
        for action in range(8):assert abs(y[j==action].mean()-q.ravel()[action])<.025
        w=np.ones(8)/8
        good=env.evaluate(5,decoder,heads,w);bad=env.evaluate(0,decoder,heads,w)
        assert abs(good['true_gap'])<1e-9
        assert abs(bad['true_gap']-.54)<1e-9
        assert good['coverage_ratio']==.125


def test_unknown_training_operates_on_observed_tuples_only():
    from acmg_experiments.unknown_library import UnknownEntrySimulator,calibrate_unknown,fit_unknown_from_observations
    from acmg_experiments.coupled_lock import TerminalCoordinateDecoder
    env=UnknownEntrySimulator(8,4,3,1,1)
    ds=[TerminalCoordinateDecoder(i,4,3,str(i)) for i in range(4)]
    _,returns,_=calibrate_unknown(env.sample,8,ds,32,111)
    roots=np.full(4000,3);observed=env.sample(roots,np.random.default_rng(161))
    root,decoder,heads=fit_unknown_from_observations(roots,observed,ds,8,returns)
    assert root==3
    d,u=np.divmod(np.arange(4),2)
    target=.5+.04*(-1.)**d[:,None]+.125*(-1.)**(u[:,None]+np.arange(2)[None,:])
    xs=16+np.asarray([x for x in range(16) if (x>>1)&1])
    prediction_error=max(np.max(np.abs(heads[decoder(int(x))].reshape(4,2)-target)) for x in xs)
    gap=env.evaluate(root,decoder,heads,np.ones(8)/8)['true_gap']
    assert 0<=gap<=2*prediction_error+1e-9


def test_output_completion_covers_every_matrix_before_evaluation():
    from run_structure_baselines import materialize_output_matrices
    from acmg_experiments.library_game import LibraryGame,library_latent,make_library,fit_library_policy
    from acmg_experiments.coordinate import train_postcover,evaluate_fitted
    from acmg_experiments.coupled_lock import CoupledLockGame,coupled_lock,TerminalCoordinateDecoder
    from acmg_experiments.pce import uniform_policy_covers
    for env in [LibraryGame(library_latent(1),3,2),CoupledLockGame(coupled_lock(3,1),3,2)]:
        ds=[TerminalCoordinateDecoder(i,3,3,str(i)) for i in range(3)]
        covers=uniform_policy_covers(env)
        if isinstance(env,LibraryGame):
            lib=make_library(8)
            data=env.collect_library_observations(lib,np.ones(8)/8,256,np.random.default_rng(987))
            policies,_=fit_library_policy(env,ds,data)
        else:
            policies,_,_=train_postcover(env,covers,ds,'real',64,987)
        materialize_output_matrices(env,policies)
        sizes=[len(p.cache) for p in policies]
        evaluate_fitted(env,covers,policies,[])
        assert [len(p.cache) for p in policies]==sizes

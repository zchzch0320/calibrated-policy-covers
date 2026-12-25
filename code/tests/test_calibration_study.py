import numpy as np
from acmg_experiments.calibration_study import (StudyGame,TaskView,l1_values_gradient,l1_weights,
    collect_histograms,fit_histograms,evaluate_responses,encode_covers,decode_covers)
from acmg_experiments.coordinate import FittedStage,fit_coordinate_pe
from acmg_experiments.coupled_lock import TerminalCoordinateDecoder,coupled_lock
from acmg_experiments.pce import uniform_policy_covers,run_pce


def setup(h=3,p=3):
    env=StudyGame(coupled_lock(h,17),p,1)
    ds=[TerminalCoordinateDecoder(i,p,h,str(i)) for i in range(p)]
    return env,ds


def test_observable_l1_identity_and_gradient():
    rng=np.random.default_rng(918)
    occupancy=rng.dirichlet([1,1],size=7).T
    events=[occupancy]+[rng.dirichlet([1,1],size=2).T@occupancy for _ in range(5)]
    d=np.concatenate(events); w=rng.dirichlet(np.ones(7))
    values,gradient=l1_values_gradient(d,w)
    assert np.isclose(values.max(),l1_values_gradient(occupancy,w)[0].max())
    for j in range(7):
        direction=np.eye(7)[j]*1e-6
        diff=(l1_values_gradient(d,w+direction)[0]-l1_values_gradient(d,w-direction)[0])/2e-6
        assert np.allclose(diff,gradient[:,j],atol=1e-6)
    chosen,_=l1_weights(d)
    assert l1_values_gradient(d,chosen)[0].max()<=l1_values_gradient(d,np.ones(7)/7)[0].max()+1e-6


def test_batched_simulator_distribution_and_episode_accounting():
    env,ds=setup(); cover=uniform_policy_covers(env)
    xs,actions=env.rollout_batch(cover[0],np.zeros(60000,dtype=int),np.random.default_rng(49))
    assert env.training_episodes==60000
    expected=.5
    for h in range(env.H):
        assert abs(ds[1](xs[:,h]).mean()-expected)<.01
        assert np.all(np.abs(np.bincount(actions[:,h],minlength=4)/len(xs)-.25)<.01)
        expected*= (3-1/env.H)/4


def test_weighted_histogram_fitter_matches_tuple_fitter_and_certificate():
    env,ds=setup(); covers=uniform_policy_covers(env); weights=[np.ones(1) for _ in covers]
    snapshots,_=collect_histograms(env,covers,weights,[40,80],83)
    assert env.training_episodes==2*80
    assert np.all(snapshots[80]>=snapshots[40])
    for task in ['success','failure','action_tradeoff']:
        view=TaskView(env,task); actual,_=fit_histograms(view,ds,snapshots[80])
        expected=[None]*env.H
        expected[-1]=FittedStage(view,env.H-1,ds[0],np.zeros((2,env.J)))
        for h in range(env.H-2,-1,-1):
            x,j,y=np.nonzero(snapshots[80][h]); counts=snapshots[80][h][x,j,y]
            xs=np.repeat(x,counts)+h*env.width; js=np.repeat(j,counts)
            nxt=np.repeat(y,counts)+(h+1)*env.width
            labels=[expected[h+1].solve(int(t))[2] for t in nxt]
            decoder,heads=fit_coordinate_pe(xs,js,labels,ds,env.J,env.H-h-1,1e-4)
            expected[h]=FittedStage(view,h,decoder,heads)
        for h in range(env.H):
            assert expected[h].decoder.coordinate==actual[h].decoder.coordinate
            assert np.allclose(expected[h].heads,actual[h].heads)
        diagnostic=evaluate_responses(view,actual,[[.5,.5]]*env.H)
        assert diagnostic['true_gap']<=diagnostic['certificate']+1e-10


def test_public_rewards_do_not_reveal_decoder_and_reuse_cost_is_zero():
    env,ds=setup(); other=StudyGame(coupled_lock(3,17),3,2)
    for task in ['success','failure','action_tradeoff']:
        a,b=TaskView(env,task),TaskView(other,task)
        for h in range(env.H):
            for bits in range(env.width):
                assert np.array_equal(a.reward_matrix(h,h*env.width+bits),b.reward_matrix(h,h*env.width+bits))
    covers=uniform_policy_covers(env)
    buffers,_=collect_histograms(env,covers,[np.ones(1)]*env.H,[24],2)
    before=env.training_episodes
    for task in ['success','failure','action_tradeoff']: fit_histograms(TaskView(env,task),ds,buffers[24])
    assert env.training_episodes==before


def test_provider_compact_serialization_preserves_actions():
    env,ds=setup()
    covers,_=run_pce(env,ds,np.random.default_rng(30),3,2,2,.15,.4,rounds=1)
    compact=decode_covers(encode_covers(covers))
    for original,restored in zip(covers,compact):
        for a,b in zip(original,restored):
            for h in range(env.H):
                for x in range(env.width):
                    assert np.array_equal(a.action_probabilities(h,h*env.width+x),b.action_probabilities(h,h*env.width+x))

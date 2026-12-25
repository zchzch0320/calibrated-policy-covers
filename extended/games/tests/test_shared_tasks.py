import numpy as np
from acmg_experiments.shared_tasks import make_case,PublicTask,compact_covers
from acmg_experiments.calibration_study import (l1_weights,l1_values_gradient,
    collect_histograms,fit_histograms,evaluate_responses)
from acmg_experiments.pce import uniform_policy_covers,run_pce


def test_multistate_l1_identity_and_gradient():
    rng=np.random.default_rng(91);S=4;M=5
    p=rng.dirichlet(np.ones(S),size=M).T
    d=np.concatenate([p,rng.dirichlet(np.ones(S),size=S).T@p])
    w=rng.dirichlet(np.ones(M));v,g=l1_values_gradient(d,w,states=S)
    assert np.isclose(v.max(),l1_values_gradient(p,w,states=S)[0].max())
    for j in range(M):
        step=np.eye(M)[j]*1e-6
        diff=(l1_values_gradient(d,w+step,states=S)[0]-l1_values_gradient(d,w-step,states=S)[0])/2e-6
        assert np.allclose(diff,g[:,j],atol=1e-5)
    chosen,_=l1_weights(d,states=S)
    assert l1_values_gradient(d,chosen,states=S)[0].max()<=l1_values_gradient(d,np.ones(M)/M,states=S)[0].max()+1e-6


def test_radix_emissions_sampling_and_public_reward():
    env,ds=make_case('branch',3,4,.1,9);cover=uniform_policy_covers(env)
    xs,acts=env.rollout_batch(cover[0],np.zeros(30000,dtype=int),np.random.default_rng(9))
    truth=next(d for d in ds if d.coordinate==env.true_coordinate)
    law=env._latent_game.d0.copy()
    for h in range(env.H):
        assert np.max(np.abs(np.bincount(truth(xs[:,h]),minlength=4)/len(xs)-law))<.015
        for z in range(env.S):
            for k in range(env.nuisance_size):
                assert env._decode_id(env.observation_id(h,z,k))==(h,z,k)
        if h<env.H-1: law=np.einsum('s,sabz->z',law,env._latent_game.P[h])/env.J
    other,_=make_case('branch',3,4,.1,10)
    for task in range(8):
        for h in range(3):
            for x in range(env.width):
                assert np.array_equal(PublicTask(env,task).reward_matrix(h,h*env.width+x),
                                      PublicTask(other,task).reward_matrix(h,h*env.width+x))
    assert env.training_episodes==30000


def test_multistate_fit_and_true_response_certificate():
    env,ds=make_case('branch',3,4,.1,9);covers=uniform_policy_covers(env)
    buffers,_=collect_histograms(env,covers,[np.ones(1)]*3,[80],4)
    law=env._latent_game.d0;mix=[law]
    for h in range(2):law=np.einsum('s,sabz->z',law,env._latent_game.P[h])/env.J;mix.append(law)
    episodes=env.training_episodes
    for task in range(8):
        view=PublicTask(env,task);fit,_=fit_histograms(view,ds,buffers[80])
        cached=[len(p.cache) for p in fit]
        result=evaluate_responses(view,fit,mix)
        assert cached==[len(p.cache) for p in fit]
        assert result['true_gap']<=result['certificate']+1e-8
        assert all(p.heads.shape==(4,4) for p in fit)
    assert env.training_episodes==episodes==160


def test_multistate_provider_serialization():
    env,ds=make_case('branch',3,4,.1,9)
    covers,_=run_pce(env,ds,np.random.default_rng(2),3,2,2,.15,.4,rounds=1)
    _,compact=compact_covers(covers)
    for stage,restored in zip(covers,compact):
        for a,b in zip(stage,restored):
            for h in range(3):
                for x in range(env.width):
                    assert np.array_equal(a.action_probabilities(h,h*env.width+x),b.action_probabilities(h,h*env.width+x))

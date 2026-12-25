"""Known-reward decoder baseline and matched-context pseudo-label controls."""
import argparse,csv,json
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from acmg_experiments.coordinate import (CoordinateGame,CoordinateDecoder,coupled_game,
    train_postcover,evaluate_fitted,fit_coordinate_mle,FittedStage,solve_small_matrix)
from acmg_experiments.coupled_lock import CoupledLockGame,TerminalCoordinateDecoder,coupled_lock
from acmg_experiments.pce import uniform_policy_covers,run_pce
from acmg_experiments.mixture import calibrate_mixtures


class RewardDecoder:
    name='known_reward';coordinate=-1
    def __init__(self,env):self.env=env
    def __call__(self,x):
        values=np.asarray(x)
        def one(v):return int(self.env.reward_matrix(int(v)//self.env.width,int(v))[0,0])
        if values.ndim==0:return one(values)
        return np.asarray([one(v) for v in values],dtype=int)


def reward_case(config):
    seed,budget,out=config
    env=CoordinateGame(coupled_game(5),4,seed%4)
    decoder=RewardDecoder(env);covers=uniform_policy_covers(env)
    n=budget//4;rng=np.random.default_rng(100000+seed)
    start=perf_counter();models=[]
    for h in range(4):
        data=[]
        for _ in range(n):
            joint=int(rng.integers(env.J))
            xs,_,_=env.rollout(covers[h][0],rng,forced_actions={h:joint})
            data.append((xs[h],joint,xs[h+1]))
        models.append(fit_coordinate_mle(data,[decoder],env.J,20))
    policies=[None]*5;values=np.array([0.,1.])
    policies[-1]=FittedStage(env,4,decoder,np.zeros((2,env.J)))
    for h in range(3,-1,-1):
        probability=models[h][1]
        head=values[0]+probability*(values[1]-values[0])
        policies[h]=FittedStage(env,h,decoder,head)
        values=np.asarray([solve_small_matrix((head[z]+z).reshape(2,2))[2] for z in range(2)])
    elapsed=perf_counter()-start
    gap=evaluate_fitted(env,covers,policies,models)['true_gap']
    row=dict(kind='reward_decoded',seed=seed,H=5,total_episodes=4*n,budget_target=budget,
             total_seconds=elapsed,true_gap=gap)
    (Path(out)/f'reward_seed{seed}.json').write_text(json.dumps(row,indent=2))
    return row


def mechanism_case(config):
    seed,out=config;h=6;p=4;n=512
    env=CoupledLockGame(coupled_lock(h,seed),p,seed%p)
    ds=[TerminalCoordinateDecoder(i,p,h,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(ds)
    covers,pce=run_pce(env,ds,np.random.default_rng(seed+100),64,24,24,.15,.4)
    weights,cal=calibrate_mixtures(env,covers,ds,64,.005,seed+300)
    rows=[]
    for method,draws in [('model',1),('model',4),('model',16),('real',1)]:
        policies,models,stats=train_postcover(env,covers,ds,method,n,100000+seed,
                                             denominator=h,weights=weights,pseudo_draws=draws)
        gap=evaluate_fitted(env,covers,policies,models)['true_gap']
        overhead=pce['pce_episodes']+cal['calibration_episodes']
        rows.append(dict(kind='matched_context',seed=seed,H=h,method=method,
                         pe_contexts_per_stage=n,true_gap=gap,total_episodes=overhead+stats['post_episodes'],
                         total_seconds=pce['pce_seconds']+cal['calibration_seconds']+stats['post_seconds'],**stats))
    (Path(out)/f'mechanism_seed{seed}.json').write_text(json.dumps(rows,indent=2))
    return rows


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',required=True);a.add_argument('--recurrent-results',required=True)
    args=a.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with open(args.recurrent_results) as f:old=list(csv.DictReader(f))
    jobs=[(int(r['seed']),int(float(r['total_episodes'])),str(out)) for r in old
          if r['H']=='5' and r['allocation_n']=='1024' and r['cover']=='pce' and r['method']=='model']
    with ProcessPoolExecutor(max_workers=4) as ex:
        reward=list(ex.map(reward_case,jobs))
        mechanism=list(ex.map(mechanism_case,[(s,str(out)) for s in range(6)]))
    (out/'summary.json').write_text(json.dumps(dict(reward=reward,mechanism=mechanism,status='complete'),indent=2))

"""Full-cost learned-cover-mixture experiment; each case is independently saved."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from acmg_experiments.coordinate import train_postcover,evaluate_fitted
from acmg_experiments.coupled_lock import CoupledLockGame,TerminalCoordinateDecoder,coupled_lock,analytic_lock
from acmg_experiments.mixture import calibrate_mixtures,evaluate_weighted_cover
from acmg_experiments.pce import run_pce,uniform_policy_covers


def case(config):
    h,p,seed,nreg,ncal,beta,sizes,out=config
    env=CoupledLockGame(coupled_lock(h,seed),p,seed%p)
    ds=[TerminalCoordinateDecoder(i,p,h,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(ds)
    start=perf_counter()
    covers,pce=run_pce(env,ds,np.random.default_rng(seed+100),nreg,24,24,.15,.4)
    if not all(covers): raise RuntimeError('empty PCE cover')
    weights,cal=calibrate_mixtures(env,covers,ds,ncal,beta,seed+300)
    equal=[np.ones(len(v))/len(v) for v in covers]
    evaluated={name:evaluate_weighted_cover(env,covers,w) for name,w in [('equal',equal),('learned',weights)]}
    pce_cost=int(pce['pce_episodes']);cal_cost=int(cal['calibration_episodes'])
    rows=[]
    for n in sizes:
        budget=pce_cost+cal_cost+2*(h-1)*n
        for name,selected,w,overhead,over_time in [
            ('pce_learned',covers,weights,pce_cost+cal_cost,pce['pce_seconds']+cal['calibration_seconds']),
            ('pce_equal',covers,None,pce_cost,pce['pce_seconds']),
            ('uniform',uniform_policy_covers(env),None,0,0)]:
            for method in ['model','real']:
                per=(budget-overhead)//((h-1)*(2 if method=='model' else 1))
                policies,models,stats=train_postcover(env,selected,ds,method,per,100000+seed,
                                                    denominator=h,weights=w)
                metrics=evaluate_fitted(env,selected,policies,models)
                rows.append(dict(H=h,p=p,seed=seed,n_reference=n,cover=name,method=method,
                                 budget_target=budget,total_episodes=overhead+stats['post_episodes'],
                                 pce_episodes=pce_cost if name.startswith('pce') else 0,
                                 calibration_episodes=cal_cost if name=='pce_learned' else 0,
                                 total_seconds=over_time+stats['post_seconds'],
                                 true_gap=metrics['true_gap'],**stats))
    output=Path(out)
    with (output/f'case_H{h}_p{p}_seed{seed}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    details=dict(H=h,p=p,seed=seed,elapsed=perf_counter()-start,pce=pce,calibration=cal,
                 evaluated=evaluated,analytic=analytic_lock(h))
    (output/f'case_H{h}_p{p}_seed{seed}.json').write_text(json.dumps(details,indent=2))
    return dict(H=h,seed=seed,pce_episodes=pce_cost,calibration_episodes=cal_cost,
                equal_ratio=evaluated['equal']['weighted_min_ratio'],
                learned_ratio=evaluated['learned']['weighted_min_ratio'],
                elapsed=details['elapsed'],results=[{k:r[k] for k in ['n_reference','cover','method','true_gap']} for r in rows])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--horizons',type=int,nargs='+',default=[6,10])
    parser.add_argument('--seeds',type=int,default=8)
    parser.add_argument('--p',type=int,default=4)
    parser.add_argument('--n-regression',type=int,default=64)
    parser.add_argument('--n-calibration',type=int,default=64)
    parser.add_argument('--beta',type=float,default=.005)
    parser.add_argument('--sizes',type=int,nargs='+',default=[128,512,2048])
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    manifest=dict(arguments={k:v for k,v in vars(args).items() if k!='output'},python=platform.python_version(),numpy=np.__version__,
                  status='running')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    configurations=[(h,args.p,s,args.n_regression,args.n_calibration,args.beta,args.sizes,args.output)
                    for h in args.horizons for s in range(args.seeds)]
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(case,configurations): print(json.dumps(result),flush=True)
    rows=[]
    for f in sorted(output.glob('case_*.csv')):
        with f.open() as reader: rows.extend(csv.DictReader(reader))
    with (output/'all_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    manifest.update(status='complete',elapsed=perf_counter()-start,rows=len(rows))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))

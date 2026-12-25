"""Matched-information, complete-budget reweighting comparisons."""
import argparse,csv,json,platform
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from acmg_experiments.coordinate import train_postcover,evaluate_fitted
from acmg_experiments.coupled_lock import CoupledLockGame,TerminalCoordinateDecoder,coupled_lock
from acmg_experiments.mixture import calibrate_mixtures,evaluate_weighted_cover
from acmg_experiments.mixture_baselines import weights_from_calibration
from acmg_experiments.pce import run_pce,uniform_policy_covers
from acmg_experiments.library_game import LibraryGame,library_latent,make_library,EntryPolicy,fit_library_policy


def materialize_output_matrices(env,policies):
    """Charge every distinct output matrix in these binary-head benchmarks.

    All-zero/all-one public bit strings cover both values of every
    candidate coordinate. Known intermediate rewards are zero and the
    terminal reward is the public outcome bit. No true decoder is used.
    """
    start=perf_counter()
    for h,policy in enumerate(policies):
        for bits in [0,env.width-1]:
            policy.solve(h*env.width+bits)
    return perf_counter()-start


def save_case(out,key,rows,details):
    path=Path(out)
    with (path/f'{key}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (path/f'{key}.json').write_text(json.dumps(details,indent=2))
    return dict(case=key,rows=len(rows))


def public_case(config):
    m,seed,out=config;p=6
    env=LibraryGame(library_latent(1 if seed%2 else -1),p,seed%p)
    ds=[TerminalCoordinateDecoder(i,p,3,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(ds)
    library=make_library(m);np.random.default_rng(seed+7701).shuffle(library)
    uniform=EntryPolicy(.5,'uniform_actions');covers=[[uniform],library,[uniform]]
    lp,cal=calibrate_mixtures(env,covers,ds,32,.005,seed+300)
    best=max(library,key=lambda policy:policy.entry_probability)
    other=min(library,key=lambda policy:policy.entry_probability)
    variants=[('lp',library,lp[1],cal['calibration_episodes'],cal['calibration_seconds']),
              ('equal',library,np.ones(m)/m,0,0),
              ('uniform_actions',[uniform],np.ones(1),0,0),
              ('public_best',[best],np.ones(1),0,0),
              ('public_endpoints',[best,other],np.ones(2)/2,0,0)]
    rows=[]
    for name,policies,w,overhead,seconds in variants:
        diagnostic=evaluate_weighted_cover(env,[[uniform],policies,[uniform]],
                                           [np.ones(1),w,np.ones(1)])
        ratio=diagnostic['weighted_cover_stages'][1]['min_ratio']
        for budget in [8192,32768,131072]:
            n=budget-int(overhead);start=perf_counter()
            data=env.collect_library_observations(policies,w,n,np.random.default_rng(seed+100000+budget))
            fitted,_=fit_library_policy(env,ds,data)
            completion=materialize_output_matrices(env,fitted)
            elapsed=perf_counter()-start
            gap=evaluate_fitted(env,covers,fitted,[])['true_gap']
            rows.append(dict(kind='public',M=m,H=3,seed=seed,method=name,budget=budget,
                total_episodes=budget,provider_episodes=0,calibration_episodes=int(overhead),fit_episodes=n,
                total_seconds=seconds+elapsed,fit_seconds=elapsed,output_completion_seconds=completion,
                coverage_ratio=ratio,true_gap=gap))
    return save_case(out,f'case_public_M{m}_seed{seed}',rows,dict(calibration=cal))


def pce_case(config):
    H,seed,out=config;p=4
    start=perf_counter()
    env=CoupledLockGame(coupled_lock(H,seed),p,seed%p)
    ds=[TerminalCoordinateDecoder(i,p,H,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(ds)
    covers,pce=run_pce(env,ds,np.random.default_rng(seed+100),64,24,24,.15,.4)
    lp,cal=calibrate_mixtures(env,covers,ds,64,.005,seed+300)
    pc,cc=int(pce['pce_episodes']),int(cal['calibration_episodes'])
    variants=[];diagnostics={}
    for name in ['lp','event_max','event_subset','greedy','equal']:
        if name=='lp':w,optimization=lp,cal['calibration_lp_seconds']
        else:w,optimization=weights_from_calibration(covers,cal,name)
        cost=cc if name!='equal' else 0
        seconds=cal['calibration_collection_seconds']+optimization if cost else 0.
        diagnostics[name]=dict(optimization_seconds=optimization,
                               **evaluate_weighted_cover(env,covers,w))
        variants.append((name,covers,w,pc+cost,pce['pce_seconds']+seconds,cost))
    uni=uniform_policy_covers(env);uw=[np.ones(len(v))/len(v) for v in uni]
    diagnostics['uniform_actions']=evaluate_weighted_cover(env,uni,uw)
    variants.append(('uniform_actions',uni,uw,0,0.,0))
    rows=[]
    for nref in [1024,4096,16384]:
        budget=pc+cc+2*(H-1)*nref
        for name,selected,w,overhead,seconds,cost in variants:
            per=(budget-overhead)//(H-1)
            policies,models,stats=train_postcover(env,selected,ds,'real',per,100000+seed,
                                                denominator=H,weights=w)
            completion=materialize_output_matrices(env,policies)
            stats['post_seconds']+=completion
            gap=evaluate_fitted(env,selected,policies,models)['true_gap']
            rows.append(dict(kind='pce',M=max(map(len,covers)),H=H,seed=seed,method=name,
                n_reference=nref,budget=budget,total_episodes=overhead+stats['post_episodes'],
                provider_episodes=pc if name!='uniform_actions' else 0,
                calibration_episodes=cost,fit_episodes=stats['post_episodes'],
                total_seconds=seconds+stats['post_seconds'],fit_seconds=stats['post_seconds'],
                output_completion_seconds=completion,
                coverage_ratio=diagnostics[name]['weighted_min_ratio'],true_gap=gap))
    return save_case(out,f'case_pce_H{H}_seed{seed}',rows,
                     dict(pce=pce,calibration=cal,diagnostics=diagnostics,elapsed=perf_counter()-start))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--kind',choices=['public','pce'],required=True)
    a.add_argument('--output',required=True);a.add_argument('--workers',type=int,default=8)
    a.add_argument('--seeds',type=int);args=a.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    count=args.seeds or (16 if args.kind=='public' else 8)
    cases=[(v,s,str(out)) for v in ([8,32,128] if args.kind=='public' else [6,10]) for s in range(count)]
    manifest=dict(arguments={k:v for k,v in vars(args).items() if k!='output'},seeds=count,python=platform.python_version(),numpy=np.__version__,status='running')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for result in ex.map(public_case if args.kind=='public' else pce_case,cases):print(json.dumps(result),flush=True)
    rows=[]
    for path in sorted(out.glob('case_*.csv')):
        with path.open() as f:rows.extend(csv.DictReader(f))
    with (out/'all_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    manifest.update(status='complete',elapsed=perf_counter()-start,rows=len(rows))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))

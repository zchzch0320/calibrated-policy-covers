import argparse,csv,json,platform
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from acmg_experiments.library_game import LibraryGame,library_latent,make_library,EntryPolicy,fit_library_policy
from acmg_experiments.coupled_lock import TerminalCoordinateDecoder
from acmg_experiments.mixture import calibrate_mixtures,evaluate_weighted_cover
from acmg_experiments.coordinate import evaluate_fitted


def case(config):
    m,p,seed,ncal,beta,budgets,out=config
    theta=1 if seed%2 else -1
    env=LibraryGame(library_latent(theta),p,seed%p)
    decoders=[TerminalCoordinateDecoder(i,p,3,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(decoders)
    library=make_library(m)
    np.random.default_rng(seed+7701).shuffle(library)
    uniform=EntryPolicy(.5,'uniform_actions')
    covers=[[uniform],library,[uniform]]
    weights,cal=calibrate_mixtures(env,covers,decoders,ncal,beta,seed+300)
    calibrated=int(cal['calibration_episodes'])
    diagnostic=evaluate_weighted_cover(env,covers,weights)
    rows=[]
    for name,policies,w,cost in [
        ('learned_library',library,weights[1],calibrated),
        ('uniform_library',library,np.ones(m)/m,0),
        ('uniform_actions',[uniform],np.array([1.]),0)]:
        for total in budgets:
            count=total-cost
            if count<1: raise ValueError('budget does not cover calibration')
            start=perf_counter()
            data=env.collect_library_observations(policies,w,count,np.random.default_rng(seed+100000+total))
            collection_seconds=perf_counter()-start
            fitted,fit_seconds=fit_library_policy(env,decoders,data)
            metrics=evaluate_fitted(env,covers,fitted,[])
            rows.append(dict(M=m,p=p,seed=seed,theta=theta,signal=.04,cover=name,
                             total_episodes=total,calibration_episodes=cost,fit_episodes=count,
                             total_seconds=collection_seconds+fit_seconds+
                             (cal['calibration_seconds'] if cost else 0),
                             true_gap=metrics['true_gap'],
                             learned_stage2_ratio=diagnostic['weighted_cover_stages'][1]['min_ratio']))
    output=Path(out)
    with (output/f'case_M{m}_seed{seed}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (output/f'case_M{m}_seed{seed}.json').write_text(json.dumps(dict(calibration=cal,diagnostic=diagnostic),indent=2))
    return dict(M=m,seed=seed,rows=len(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--sizes',type=int,nargs='+',default=[8,32,128])
    parser.add_argument('--budgets',type=int,nargs='+',default=[8192,32768,131072])
    parser.add_argument('--seeds',type=int,default=16)
    parser.add_argument('--p',type=int,default=6)
    parser.add_argument('--n-calibration',type=int,default=32)
    parser.add_argument('--beta',type=float,default=.005)
    parser.add_argument('--workers',type=int,default=6)
    a=parser.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    manifest=dict(arguments={k:v for k,v in vars(a).items() if k!="output"},python=platform.python_version(),numpy=np.__version__,status='running')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));start=perf_counter()
    jobs=[(m,a.p,s,a.n_calibration,a.beta,a.budgets,a.output) for m in a.sizes for s in range(a.seeds)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for result in ex.map(case,jobs):print(json.dumps(result),flush=True)
    rows=[]
    for path in sorted(out.glob('case_*.csv')):
        with path.open() as f:rows.extend(csv.DictReader(f))
    with (out/'all_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    manifest.update(status='complete',elapsed=perf_counter()-start,rows=len(rows))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))

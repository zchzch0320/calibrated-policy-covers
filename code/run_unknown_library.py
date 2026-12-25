import argparse,csv,json,platform
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from acmg_experiments.coupled_lock import TerminalCoordinateDecoder
from acmg_experiments.unknown_library import UnknownEntrySimulator,calibrate_unknown,select_unknown_weights,fit_unknown_from_observations


def case(config):
    m,seed,out=config;p=6
    hidden=int(np.random.default_rng(seed+44400).integers(m))
    env=UnknownEntrySimulator(m,p,hidden,seed%p,1 if seed%2 else -1)
    ds=[TerminalCoordinateDecoder(i,p,3,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(ds)
    d,returns,cal=calibrate_unknown(env.sample,m,ds,32,seed+300)
    variants=[];records={}
    for name in ['lp','event_max','event_subset','greedy','return_best']:
        w,seconds=select_unknown_weights(d,returns,name)
        variants.append((name,w,cal['calibration_episodes'],cal['collection_seconds']+seconds,returns))
        records[name]=dict(weights=w.tolist(),optimization_seconds=seconds)
    variants.append(('equal',np.ones(m)/m,0,0.,None))
    first=np.zeros(m);first[0]=1;variants.append(('fixed_first',first,0,0.,None))
    rows=[]
    for budget in [8192,32768,131072]:
        for name,w,overhead,seconds,root_data in variants:
            count=budget-overhead;start=perf_counter()
            rng=np.random.default_rng(seed+100000+budget)
            roots=rng.choice(m,size=count,p=w);obs=env.sample(roots,rng)
            root,decoder,heads=fit_unknown_from_observations(roots,obs,ds,m,root_data)
            elapsed=perf_counter()-start
            metrics=env.evaluate(root,decoder,heads,w)
            rows.append(dict(M=m,p=p,seed=seed,method=name,budget=budget,total_episodes=budget,
                calibration_episodes=overhead,fit_episodes=count,total_seconds=seconds+elapsed,
                fit_seconds=elapsed,**metrics))
    path=Path(out);key=f'case_unknown_M{m}_seed{seed}'
    with (path/f'{key}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    # Hidden parameters below are provenance/evaluation only; all learners above
    # take the same sample callback, public labels, and observed calibration data.
    (path/f'{key}.json').write_text(json.dumps(dict(calibration=cal,methods=records,
        evaluator_instance=dict(hidden_entry=hidden,hidden_coordinate=seed%p,theta=1 if seed%2 else -1)),indent=2))
    return dict(M=m,seed=seed,rows=len(rows))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',required=True);a.add_argument('--workers',type=int,default=6)
    a.add_argument('--seeds',type=int,default=16);args=a.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    manifest=dict(arguments={k:v for k,v in vars(args).items() if k!='output'},python=platform.python_version(),numpy=np.__version__,status='running')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for answer in ex.map(case,[(m,s,str(out)) for m in [8,32,128] for s in range(args.seeds)]):print(json.dumps(answer),flush=True)
    rows=[]
    for path in sorted(out.glob('case_*.csv')):
        with path.open() as f:rows.extend(csv.DictReader(f))
    with (out/'all_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    manifest.update(status='complete',elapsed=perf_counter()-start,rows=len(rows))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))

"""Full-budget coupled-game comparisons, with complete environment accounting."""
import argparse
import csv
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import numpy as np
from acmg_experiments.coordinate import CoordinateGame, CoordinateDecoder, coupled_game, train_postcover, evaluate_fitted
from acmg_experiments.pce import run_pce, uniform_policy_covers, oracle_policy_covers


def run_case(config):
    H, p, seed, n_regression, sizes, out = config
    env = CoordinateGame(coupled_game(H), p, seed % p)
    decoders = [CoordinateDecoder(i, f'coordinate_{i}') for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(decoders)
    start = perf_counter()
    covers, info = run_pce(env, decoders, np.random.default_rng(seed+100),
                          n_regression=n_regression, n_tests=24, n_centers=24,
                          gamma=.15, gamma_prime=.4)
    if not all(covers):
        raise RuntimeError('PCE returned an empty stage; no silent replacement permitted')
    pce_cost = int(info['pce_episodes'])
    cover_diagnostics = env.evaluate_policy_cover(covers)
    rows = []
    for n in sizes:
        total_budget = pce_cost + 2 * (H-1) * n
        for cover_name, selected in [('pce', covers), ('uniform', uniform_policy_covers(env)),
                                     ('privileged', oracle_policy_covers(env))]:
            for method in ['model', 'real']:
                overhead = pce_cost if cover_name == 'pce' else 0
                # Oracle rows are diagnostic and get the same post-cover allocation.
                available = total_budget-overhead if cover_name != 'privileged' else 2*(H-1)*n
                per = available // ((H-1)*(2 if method == 'model' else 1))
                policies, models, stats = train_postcover(env, selected, decoders, method, per,
                                                        seed=100000+seed, denominator=20)
                metrics = evaluate_fitted(env, selected, policies, models)
                row = dict(H=H, p=p, seed=seed, cover=cover_name, method=method, allocation_n=n,
                           budget_target=total_budget, overhead_episodes=overhead,
                           total_episodes=overhead+stats['post_episodes'],
                           total_seconds=stats['post_seconds']+(info['pce_seconds'] if overhead else 0),
                           pce_reference_episodes=pce_cost, n_pce_regression=n_regression,
                           n_pce_tests=24, n_pce_centers=24, gamma=.15, gamma_prime=.4,
                           pce_rounds=info['pce_rounds'], pce_oracle_calls=info['pce_oracle_calls'] if overhead else 0,
                           **stats, **metrics)
                rows.append(row)
    target = Path(out)/f'case_H{H}_p{p}_seed{seed}.csv'
    with target.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    diagnostic = dict(H=H,p=p,seed=seed,elapsed=perf_counter()-start,**info,**cover_diagnostics)
    (Path(out)/f'pce_H{H}_p{p}_seed{seed}.json').write_text(json.dumps(diagnostic, indent=2))
    return diagnostic


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds',type=int,default=12)
    parser.add_argument('--horizons',type=int,nargs='+',default=[3,5])
    parser.add_argument('--p',type=int,default=4)
    parser.add_argument('--n-regression',type=int,default=64)
    parser.add_argument('--sizes',type=int,nargs='+',default=[64,256,1024])
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args(); Path(args.output).mkdir(parents=True,exist_ok=True)
    configs=[(h,args.p,s,args.n_regression,args.sizes,args.output) for h in args.horizons for s in range(args.seeds)]
    manifest=dict(arguments={k:v for k,v in vars(args).items() if k!='output'},python=platform.python_version(),numpy=np.__version__,
                  status='running',cases=len(configs))
    path=Path(args.output)/'manifest.json'; path.write_text(json.dumps(manifest,indent=2))
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(run_case,c) for c in configs]
        for future in as_completed(futures):
            done=future.result()
            print(json.dumps({k:done[k] for k in ['H','p','seed','elapsed','pce_episodes','policy_cover_max_deficit']}),flush=True)
    # Aggregate only cases in the requested grid, even if other CSVs exist.
    rows = []
    for h, p, seed, _, sizes, folder in configs:
        case = Path(folder) / f"case_H{h}_p{p}_seed{seed}.csv"
        with case.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        if len(records) != 6 * len(sizes):
            raise ValueError(f"Incomplete recurrent-reward case: {case.name}")
        rows.extend(records)
    with (Path(args.output) / "all_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest.update(status='complete',elapsed=perf_counter()-start)
    path.write_text(json.dumps(manifest,indent=2))

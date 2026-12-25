"""Post hoc replay of the matched mixtures at the primary cap.

Run in the frozen environment with noisy_bottleneck_study on PYTHONPATH.
The buffer directory and output path are the two command-line arguments.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from noisy_bottleneck_study import TerminalTask, fit_histograms, make_bottleneck, source_hash
from acmg_experiments.core import best_response_max, best_response_min, state_action_occupancy


def exact_errors(view, policies):
    game = view.evaluate_augmented_game()
    pi = np.empty((view.H, game.S, view.A))
    nu = np.empty((view.H, game.S, view.B))
    q = np.empty_like(game.R)
    value = np.empty((view.H, game.S))
    for h, fitted in enumerate(policies):
        for z in range(view.S):
            for k in range(view.nuisance_size):
                s = z * view.nuisance_size + k
                x = view.observation_id(h, z, k)
                pi[h,s], nu[h,s], value[h,s] = fitted.solve(x)
                q[h,s] = fitted.q(x)
    max_policy, upper = best_response_max(game, nu)
    min_policy, lower = best_response_min(game, pi)
    target = game.R.copy()
    target[:-1] += np.einsum('hsabx,hx->hsab', game.P, value[1:])
    error = np.abs(q - target)
    occupancy = [state_action_occupancy(game, max_policy, nu)[1],
                 state_action_occupancy(game, pi, min_policy)[1]]
    residual = np.array([(mu * error).sum(axis=(1,2,3)) for mu in occupancy])
    # Augmented states are stored in latent-state-major order during evaluation.
    late_error = error[-2].reshape(view.S,view.nuisance_size,view.J)
    late_mu = sum(mu[-2] for mu in occupancy).reshape(late_error.shape)
    summary = dict(gap=upper-lower, br=float(residual.sum()),
                br_early=float(residual[:,:-2].sum()), br_last=float(residual[:,-2].sum()),
                br_last_lanes=float((late_mu[1:] * late_error[1:]).sum()),
                last_cell_mae=float(late_error[1:].mean()))
    return summary, error, occupancy[0]+occupancy[1]


def replay(data):
    seed, case, packed = data
    env, decoders = make_bottleneck(10,4,seed)
    rows = {r['method']:r for r in case['rows'] if r['cap']==5}
    stages = {}
    counts = {}
    early_visits = {}
    for arm, raw in packed.items():
        row = rows[arm]
        n = row['fit']//9
        with np.load(io.BytesIO(raw),allow_pickle=False) as snapshots:
            hist = snapshots['n'+str(n)]
        assert hist.shape==(9,16,16,16) and np.all(hist.sum(axis=(1,2,3))==n)
        stages[arm]=hist
        labels=np.arange(env.width)//(env.S**env.true_coordinate)%env.S
        cells=np.stack([hist[-1,labels==z].sum(axis=(0,2)) for z in (1,2,3)])
        assert cells.sum(axis=1).tolist()==row['lane_visits'] and np.min(cells)>0
        counts[arm]=cells.tolist()
        early_visits[arm]=int(hist[:-1,labels>0].sum())
    assert rows['lp']['fit']==rows['greedy']['fit']
    fits={}
    original_paths={}
    for early in stages:
        for last in stages:
            hists=np.concatenate((stages[early][:-1],stages[last][-1:]))
            metrics=[]
            for task in range(4):
                view=TerminalTask(env,task)
                policies,_=fit_histograms(view,decoders,hists)
                measurement, error, path_mass=exact_errors(view,policies)
                if early==last:
                    saved=next(t for t in rows[early]['tasks'] if t['task']==task)
                    np.testing.assert_allclose([measurement['gap'],measurement['br']],
                                               [saved['gap'],saved['br_residual']],rtol=0,atol=1e-9)
                    original_paths[early,task]=(error,path_mass)
                metrics.append(measurement)
            fits[early+'_'+last]=metrics
    assert env.training_episodes==0
    cell_error={}
    for task in range(4):
        reference=(original_paths['lp',task][1]+original_paths['greedy',task][1])/2
        for arm in stages:
            error=original_paths[arm,task][0]
            by_stage=(error*reference).sum(axis=(1,2,3))
            metrics=fits[arm+'_'+arm][task]
            metrics['common_paths_early']=float(by_stage[:-2].sum())
            metrics['common_paths_last']=float(by_stage[-2])
            cell_error[arm,task]=error[-2].reshape(env.S,env.nuisance_size,env.J)[1:].mean(axis=1)
    return dict(seed=seed,counts=counts,fits=fits,early_visits=early_visits,
                final_cell_errors={arm:np.mean([cell_error[arm,t] for t in range(4)], axis=0).tolist()
                                   for arm in stages})


def main(directory, output, fresh=False):
    if fresh:
        # New runs use the recorded implementation version and new buffers.
        version=json.loads((directory/'version.json').read_text())
        assert source_hash()==version['base']
    else:
        root=directory.resolve().parents[2]
        versions=json.loads((root/'source_versions.json').read_text())
        assert source_hash()==versions['lanes']['distributed']
        checks={path:digest for digest,path in (row.split('  ',1) for row in
                (root/'CHECKSUMS.sha256').read_text().splitlines())}
    def load(path):
        data=path.read_bytes()
        if not fresh:
            assert hashlib.sha256(data).hexdigest()==checks[path.relative_to(root).as_posix()]
        return data
    jobs=[]
    for seed in range(20064,20096):
        folder=directory.resolve()/str(seed)
        case=json.loads(load(folder/'case.json'))
        assert case['seed']==seed
        packed={a:load(folder/(a+'.npz')) for a in ('lp','greedy')}
        jobs.append((seed,case,packed))
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(replay,jobs))
    staged=output.with_suffix('.tmp')
    staged.write_text(json.dumps(rows,allow_nan=False),encoding='utf8')
    staged.replace(output)
    print(f'{len(rows)} seeds, 512 four-task/arm-combination fits, original gaps and residuals replayed',flush=True)


if __name__=='__main__':
    import argparse
    if not __debug__:
        raise SystemExit('Run without -O to keep the replay checks enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fresh', action='store_true', help='Read a new run with version.json')
    args = parser.parse_args()
    main(args.directory, args.output, args.fresh)

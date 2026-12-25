"""Attribute empty final-stage action cells using the exact, frozen PCE library."""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from mechanism_study import exact_population, restore_covers
from noisy_bottleneck_study import make_bottleneck
from acmg_experiments.calibration_study import frequency_table
from acmg_experiments.mixture_baselines import empirical_objective


def audit(case):
    seed = int(case.name.split("seed")[-1])
    env, ds = make_bottleneck(10, 4, seed)
    provider = json.loads((case/"provider.json").read_text())
    covers = restore_covers(provider["covers"])
    mats, _, reaches = exact_population(env, covers, ds)
    h = 8
    true_decoder = next(i for i,d in enumerate(ds) if d.coordinate==env.true_coordinate)
    with np.load(case/"calibration.npz") as cal:
        empirical = frequency_table(cal,covers,ds,256,4)[0][h]
    true_rows = empirical[4*true_decoder:4*true_decoder+4]
    lp = np.array(json.loads((case/"lp_cal256_fits.json").read_text())["weights"][h])
    greedy = np.array(json.loads((case/"greedy_cal256_fits.json").read_text())["weights"][h])
    scores = empirical_objective(empirical,lp,.005)
    with np.load(case/"lp_cal256_histograms.npz") as buf:
        n = max(int(k[1:]) for k in buf)
        hist = buf[f"n{n}"][h]
    D = mats[h]
    count = D.shape[1]
    # Single feasible mixture maximizing the minimum of the three lane probabilities.
    res = linprog(np.r_[np.zeros(count),-1.], A_ub=np.c_[-D[1:],np.ones(3)],
        b_ub=np.zeros(3), A_eq=[np.r_[np.ones(count),0.]],b_eq=[1.],bounds=(0,1),method="highs")
    assert res.success
    joint_oracle = D @ res.x[:-1]
    # Exploratory objective checks. Only the original empirical LP was used for training.
    def ratio_solution(table, slack):
        maxima = table.max(axis=1)
        use = maxima > 0
        sol = linprog(np.r_[np.zeros(count),-1.], A_ub=np.c_[-table[use],maxima[use]],
                      b_ub=np.full(use.sum(),slack), A_eq=[np.r_[np.ones(count),0.]],
                      b_eq=[1.],bounds=(0,1),method="highs")
        assert sol.success
        return sol.x[:-1]
    empirical_zero = D @ ratio_solution(empirical,0)
    population_zero = D @ ratio_solution(D,0)
    # How much simultaneous true lane coverage is feasible at the attained empirical score?
    face = linprog(np.r_[np.zeros(count),-1.],
        A_ub=np.vstack([np.c_[-D[1:],np.ones(3)],np.c_[-empirical,np.zeros(len(empirical))]]),
        b_ub=np.r_[np.zeros(3),.01-scores*empirical.max(axis=1)+1e-10],
        A_eq=[np.r_[np.ones(count),0.]],b_eq=[1.],bounds=(0,1),method="highs")
    assert face.success
    qu = .25*(7/16-3/(80*10))**8
    labels = ds[true_decoder](h*env.width+np.arange(env.width))
    # Sufficient for <=.05 chance of any empty cell among three lanes and J actions.
    goal = env.J*(-math.expm1(math.log(.05/(3*env.J))/n))
    rows=[]
    for lane in (1,2,3):
        cells=hist[labels==lane].sum(axis=(0,2))
        actual=D[lane]; best=float(actual.max()); q=float(actual@lp)
        emp=true_rows[lane]; cap=float(emp.max()); ids=np.flatnonzero(cells==0)
        rows.append(dict(seed=seed,lane=lane,n=n,members=count,empty_stage=h in provider["pce"]["empty_stages"],
            visits=int(cells.sum()),empty_cells=len(ids),missing_action_ids=" ".join(map(str,ids)),
            max_reach=reaches[h][lane],best=best,lp=q,greedy=actual@greedy,equal=actual.mean(),uniform=qu,
            oracle_joint_floor=res.x[-1],oracle_lane=joint_oracle[lane],floor95=goal,
            cell_empirical_noslack=n*empirical_zero[lane]/16,cell_population_noslack=n*population_zero[lane]/16,
            cell_empirical_face_joint_floor=n*face.x[-1]/16,
            cell_lp=n*q/16,cell_best=n*best/16,cell_joint_floor=n*res.x[-1]/16,cell_uniform=n*qu/16,
            lp_over_best=q/best,best_over_max=best/reaches[h][lane],weight_best_half=lp[actual>=.5*best].sum(),
            best_member_cal_hits=int(round(256*emp[int(np.argmax(actual))])),empirical_max=cap,
            empirical_q=emp@lp,empirical_t=scores,slack_free=bool(scores*cap<=.01+1e-12),
            expected_empty_lp=16*math.exp(n*math.log1p(-q/16)),
            expected_empty_best=16*math.exp(n*math.log1p(-best/16))))
    assert sum(r["visits"] for r in rows)<=n
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    cases=sorted(a.base.glob("noisy_H10_A4_seed*"))
    assert len(cases)==32
    with ProcessPoolExecutor(6) as pool:
        rows=[r for group in pool.map(audit,cases) for r in group]
    assert len({r["seed"] for r in rows if r["empty_cells"]})==11
    with a.out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("Audited 96 lanes in 32 seeds.")

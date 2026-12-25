"""Summarize exploratory diagnostics at 5B0, with one paired observation per seed."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(cases):
    rows = []
    for case in cases:
        fits = case["fits"]
        gaps = {key:max(task["gap"] for task in tasks) for key,tasks in fits.items()}
        for arm in ("lp", "greedy"):
            counts = np.array(case["counts"][arm])
            assert counts.shape == (3, 16) and counts.min() > 0
            tasks = fits[f"{arm}_{arm}"]
            worst = max(tasks, key=lambda task:task["gap"])
            row = dict(seed=case["seed"], arm=arm, worst_gap=worst["gap"],
                       critical_visits_last=int(counts.sum()), min_cell_last=int(counts.min()),
                       median_cell_last=float(np.median(counts)), min_lane_last=int(counts.sum(axis=1).min()),
                       critical_visits_early=case["early_visits"][arm])
            for metric in ("br", "br_early", "br_last", "last_cell_mae"):
                row[metric+"_own_worst"] = worst[metric]
                row[metric+"_mean_four_tasks"] = float(np.mean([task[metric] for task in tasks]))
            for metric in ("common_paths_early", "common_paths_last"):
                row[metric+"_mean_four_tasks"] = float(np.mean([task[metric] for task in tasks]))
            row["gap_fix_early_lp"] = gaps[f"lp_{arm}"]
            row["gap_fix_early_greedy"] = gaps[f"greedy_{arm}"]
            row["gap_vary_last"] = (row["gap_fix_early_lp"]+row["gap_fix_early_greedy"])/2
            row["gap_fix_last_lp"] = gaps[f"{arm}_lp"]
            row["gap_fix_last_greedy"] = gaps[f"{arm}_greedy"]
            row["gap_vary_early"] = (row["gap_fix_last_lp"]+row["gap_fix_last_greedy"])/2
            rows.append(row)
    return rows


def main():
    cases = json.loads((ROOT/"replay_mechanism.json").read_text())
    assert [c["seed"] for c in cases] == list(range(20064,20096))
    rows = summarize(cases)
    cell_rows = []
    for case in cases:
        n_lp, n_greedy = (np.array(case["counts"][arm]) for arm in ("lp","greedy"))
        err_lp, err_greedy = (np.array(case["final_cell_errors"][arm]) for arm in ("lp","greedy"))
        unequal = n_lp!=n_greedy
        gain = ((err_greedy-err_lp)*np.sign(n_lp-n_greedy))[unequal]
        assert len(gain)>0
        score = float((np.count_nonzero(gain>0)+0.5*np.count_nonzero(gain==0))/len(gain))
        cell_rows.append(dict(seed=case["seed"],unequal_count_cells=len(gain),
                              higher_count_lower_error_share=score))
    results = []
    for metric in rows[0]:
        if metric in ("seed","arm"):
            continue
        lp,greedy = (np.array([row[metric] for row in rows if row["arm"]==arm])
                     for arm in ("lp","greedy"))
        differences = lp-greedy
        radius = t.ppf(0.975,31)*differences.std(ddof=1)/np.sqrt(32)
        results.append(dict(metric=metric,lp_mean=lp.mean(),greedy_mean=greedy.mean(),
                            lp_median=np.median(lp),greedy_median=np.median(greedy),
                            paired_mean=differences.mean(),low=differences.mean()-radius,
                            high=differences.mean()+radius,lp_lower=int((differences<0).sum())))
    by_metric = {r["metric"]:r for r in results}
    np.testing.assert_allclose(by_metric["gap_vary_early"]["paired_mean"]+by_metric["gap_vary_last"]["paired_mean"],
                               by_metric["worst_gap"]["paired_mean"], rtol=0,atol=1e-14)
    with (ROOT/"paired_seeds.csv").open(newline="") as handle:
        orig = {int(r["seed"]):r for r in csv.DictReader(handle) if float(r["cap"])==5}
    for row in rows:
        assert abs(row["worst_gap"]-float(orig[row["seed"]][row["arm"]+"_gap"]))<1e-9
    write_csv(ROOT/"mechanism_seeds.csv",rows)
    write_csv(ROOT/"mechanism_summary.csv",results)
    write_csv(ROOT/"mechanism_matched_cells.csv",cell_rows)
    shares=np.array([row["higher_count_lower_error_share"] for row in cell_rows])
    radius=t.ppf(.975,31)*shares.std(ddof=1)/np.sqrt(32)
    print("higher count / lower error, mean seed fraction and pointwise CI:",
          shares.mean(),shares.mean()-radius,shares.mean()+radius)
    for item in results:
        print(item["metric"],*(round(float(item[k]),7) for k in ("lp_mean","greedy_mean","paired_mean","low","high")))


if __name__=="__main__":
    main()

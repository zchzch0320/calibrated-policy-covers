"""Rebuild the Appendix U.5 paired ledgers from individual case files."""
import argparse
import csv
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


def export_cases(cases, out):
    out.mkdir(parents=True, exist_ok=True)
    seeds = []
    for seed in range(20064, 20096):
        case = json.loads((cases / str(seed) / "case.json").read_text())
        assert case["seed"] == seed and len(case["rows"]) == 6
        by = {(r["method"], r["cap"]): r for r in case["rows"]}
        for cap in (1.25, 2, 5):
            lp, greedy = (by[arm, cap] for arm in ("lp", "greedy"))
            for k in ("budget", "provider", "calibration", "fit", "used"):
                assert lp[k] == greedy[k], (seed, cap, k)
            overhead = lp["provider"] + lp["calibration"]
            assert lp["budget"] == ceil(cap * overhead)
            assert lp["fit"] == 9 * ((lp["budget"] - overhead) // 9)
            assert lp["used"] == overhead + lp["fit"]
            for row in (lp, greedy):
                assert len(row["tasks"]) == 4 and {r["task"] for r in row["tasks"]} == set(range(4))
                assert row["worst"] == max(r["gap"] for r in row["tasks"])
                assert all(r["gap"] <= r["certificate"] + 1e-8 for r in row["tasks"])
            seeds.append(dict(seed=seed, cap=cap, episode_cap=lp["budget"],
                              provider=lp["provider"], calibration=lp["calibration"],
                              fitting=lp["fit"], lp_gap=lp["worst"], greedy_gap=greedy["worst"],
                              diff=lp["worst"] - greedy["worst"], lp_empty_cells=lp["empty_cells"],
                              greedy_empty_cells=greedy["empty_cells"]))

    summary = []
    for cap in (1.25, 2, 5):
        rows = [r for r in seeds if r["cap"] == cap]
        diffs = [r["diff"] for r in rows]
        delta = mean(diffs)
        se = stdev(diffs) / sqrt(len(rows))
        radius = t.ppf(0.975, len(rows) - 1) * se
        baseline = mean(r["greedy_gap"] for r in rows)
        empty_lp = {r["seed"] for r in rows if r["lp_empty_cells"]}
        empty_greedy = {r["seed"] for r in rows if r["greedy_empty_cells"]}
        p = 2 * t.sf(abs(delta / se), len(rows) - 1) if se else float(delta == 0)
        summary.append(dict(cap=cap, mean_episode_cap=mean(r["episode_cap"] for r in rows),
                            lp=mean(r["lp_gap"] for r in rows), greedy=baseline,
                            lp_minus_greedy=delta, ci_low=delta-radius, ci_high=delta+radius,
                            relative_reduction=-delta / baseline, lp_empty_seeds=len(empty_lp),
                            greedy_empty_seeds=len(empty_greedy), lp_only=len(empty_lp-empty_greedy),
                            greedy_only=len(empty_greedy-empty_lp),
                            lp_lower_seeds=sum(d < 0 for d in diffs), primary_p=p if cap == 5 else ""))
    for name, data in (("paired_seeds", seeds), ("paired_summary", summary)):
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that validation checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_cases(args.cases, args.output)

"""Recompute Appendix U.5 from paired seeds at the largest complete budget."""

import csv
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


DATA = Path(__file__).resolve().parents[1] / "results" / "paired"


def largest_cap(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if float(row["cap"]) == 5]


def main():
    rows = largest_cap("paired_seeds.csv")
    if len(rows) != 32 or {int(r["seed"]) for r in rows} != set(range(20064, 20096)):
        raise ValueError("Expected one paired observation per seed, 20064 through 20095.")

    lp = [float(r["lp_gap"]) for r in rows]
    greedy = [float(r["greedy_gap"]) for r in rows]
    differences = [x - y for x, y in zip(lp, greedy)]
    n = len(differences)
    delta = mean(differences)
    radius = t.ppf(0.975, n - 1) * stdev(differences) / sqrt(n)
    metrics = {
        "lp": mean(lp),
        "greedy": mean(greedy),
        "lp_minus_greedy": delta,
        "ci_low": delta - radius,
        "ci_high": delta + radius,
        "relative_reduction": -delta / mean(greedy),
    }

    for method in ("lp", "greedy"):
        metrics[method + "_empty_seeds"] = sum(
            int(row[method + "_empty_cells"]) > 0 for row in rows
        )
    reference, = largest_cap("paired_summary.csv")
    for key, value in metrics.items():
        if not isclose(value, float(reference[key]), abs_tol=1e-12):
            raise ValueError(f"Mismatch for {key} in the archived summary.")

    print(f"Matched 10% uniform mixtures, {n} paired seeds, cap 5 B0")
    print(f"Mean worst-task Nash gap    LP {mean(lp):.6f}    Greedy {mean(greedy):.6f}")
    print(f"LP minus greedy             {delta:.6f} (95% CI [{delta-radius:.6f}, {delta+radius:.6f}])")
    print(f"Relative reduction          {metrics['relative_reduction']:.1%}")
    print(f"Seeds with empty cells      LP {metrics['lp_empty_seeds']}    Greedy {metrics['greedy_empty_seeds']}")


if __name__ == "__main__":
    main()

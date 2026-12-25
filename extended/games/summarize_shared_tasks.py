"""Summarize complete cases without treating tasks or budgets as replicates."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t


def ci(values):
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    if len(x) < 2:
        return mean, None, None
    radius = float(t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x)))
    return mean, mean-radius, mean+radius


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def summarize(root):
    protocol = json.loads((root/'protocol.json').read_text())
    cases = sorted(root.glob('*/case.json'))
    rows = []
    for path in cases:
        report = json.loads(path.read_text())
        if report['source_hash'] != protocol['source_hash']:
            raise ValueError(f'Source mismatch: {path}')
        with (path.parent/'results.csv').open() as f:
            case_rows = list(csv.DictReader(f))
        expected = len(protocol['methods'])*len(protocol['budget_fractions'])*protocol['tasks']
        if len(case_rows) != expected:
            raise ValueError(f'Incomplete case: {path}')
        rows.extend(case_rows)
    if not rows:
        raise ValueError('No complete cases yet')
    # The statistical unit is the seed, after collapsing the fixed task bank.
    grouped = defaultdict(list)
    for row in rows:
        key = row['scenario'], int(row['seed']), row['method'], float(row['budget_fraction'])
        grouped[key].append(row)
    seed_rows = []
    for (scenario, seed, method, fraction), group in sorted(grouped.items()):
        group.sort(key=lambda r:int(r['task']))
        gaps = [float(r['true_gap']) for r in group]
        first = group[0]
        seed_rows.append(dict(scenario=scenario, seed=seed, method=method,
            budget_fraction=fraction, budget=int(first['budget']),
            task0_gap=gaps[0], mean_task_gap=float(np.mean(gaps)), worst_task_gap=max(gaps),
            task0_br_residual=float(first['br_residual_sum']),
            worst_task_br_residual=max(float(r['br_residual_sum']) for r in group),
            coverage_ratio=float(first['coverage_ratio']),
            max_certificate_violation=max(float(r['true_gap'])-float(r['certificate']) for r in group),
            mean_sampling_mse=float(np.mean([float(r['sampling_mse_sum']) for r in group])),
            total_episodes=int(first['total_episodes']), total_seconds=float(first['total_seconds']),
            provider_episodes=int(first['provider_episodes']),
            calibration_episodes=int(first['calibration_episodes']),
            optimizer_failures=int(first['optimizer_failures']),
            provider_fallback_stages=int(first['provider_fallback_stages'])))
    write_csv(root/'seed_endpoints.csv', seed_rows)
    endpoints = ['task0_gap', 'mean_task_gap', 'worst_task_gap', 'total_seconds',
                 'task0_br_residual', 'worst_task_br_residual', 'coverage_ratio',
                 'max_certificate_violation', 'mean_sampling_mse']
    summaries, pairs = [], []
    groups = defaultdict(list)
    for row in seed_rows:
        groups[(row['scenario'],row['budget_fraction'],row['method'])].append(row)
    for (scenario, fraction, method), group in sorted(groups.items()):
        for endpoint in endpoints:
            mean, lo, hi = ci([r[endpoint] for r in group])
            summaries.append(dict(scenario=scenario,budget_fraction=fraction,method=method,
                endpoint=endpoint,n_seeds=len(group),mean=mean,ci95_low=lo,ci95_high=hi))
        if method == 'lp':
            continue
        lp = {r['seed']:r for r in groups[(scenario,fraction,'lp')]}
        if set(lp) != {r['seed'] for r in group}:
            raise ValueError('Unmatched seeds')
        for endpoint in endpoints:
            differences = [lp[r['seed']][endpoint]-r[endpoint] for r in group]
            mean, lo, hi = ci(differences)
            pairs.append(dict(scenario=scenario,budget_fraction=fraction,
                contrast='lp-minus-'+method,endpoint=endpoint,n_pairs=len(group),
                mean_difference=mean,ci95_low=lo,ci95_high=hi))
    write_csv(root/'summary.csv',summaries)
    write_csv(root/'paired_intervals.csv',pairs)
    # These are discrete-grid observations, not inferred sample complexities.
    crossing_groups = defaultdict(list)
    for row in seed_rows:
        crossing_groups[(row['scenario'],row['seed'],row['method'])].append(row)
    crossings = []
    for (scenario,seed,method),group in sorted(crossing_groups.items()):
        group.sort(key=lambda r:r['budget'])
        for endpoint in ['task0_gap','worst_task_gap']:
            for threshold in protocol['target_gaps']:
                hits = [r for r in group if r[endpoint] <= threshold]
                crossings.append(dict(scenario=scenario,seed=seed,method=method,endpoint=endpoint,
                    target_gap=threshold,observed_crossing=bool(hits),
                    first_crossing_cap=hits[0]['budget'] if hits else None,
                    largest_tested_cap=group[-1]['budget'],
                    nonmonotone_any_increase=any(group[i+1][endpoint]>group[i][endpoint]
                                                for i in range(len(group)-1))))
    write_csv(root/'threshold_crossings.csv',crossings)
    # Failure diagnostics counted once per case/method, not per repeated task.
    unique = {(r['scenario'],r['seed'],r['method']):r for r in seed_rows}
    status = dict(expected_cases=len(protocol['scenarios'])*len(protocol['seeds']),
        completed_cases=len(cases),rows=len(rows),source_hash=protocol['source_hash'],
        optimizer_failure_stages=sum(r['optimizer_failures'] for r in unique.values()),
        methods_with_provider_fallback=sum(r['provider_fallback_stages']>0 for r in unique.values()),
        entire_case_failure_files=[p.name for p in sorted(root.glob('failure_*.json'))],
        interval_method='Unadjusted two-sided Student t intervals across paired seeds; descriptive, not simultaneous.',
        missing_policy='Only complete cases summarized; expected/completed and failures explicitly reported.',
        threshold_policy='First observed grid crossing; failures to cross are retained and not replaced by the largest cap.')
    (root/'summary_status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    summarize(parser.parse_args().root)

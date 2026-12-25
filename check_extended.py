"""Recompute seed-level statistics and check the extended studies without training."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
from statistics import mean, stdev
from scipy.stats import t

if not __debug__:
    raise SystemExit("Validation needs assertions. Run Python without -O or PYTHONOPTIMIZE.")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results'
OUT = ROOT / 'derived' / 'extended'
STUDY = ROOT / 'extended' / 'games'
PAIR = ROOT / 'extended' / 'noisy_floor_pair'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ENV['PYTHONPATH'] = os.pathsep.join([str(STUDY), str(PAIR.parent / 'noisy_mix_followup'),
                                    ENV.get('PYTHONPATH','')])

def run(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=ENV,check=True)

def read(p):
    with p.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))

def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-9),(a,b)

def compare(p,q,keys):
    a,b=read(p),read(q)
    assert len(a)==len(b)
    for x,y in zip(a,b):
        for k in keys:
            assert x[k]==y[k]
        assert x.keys()==y.keys()
        for k in set(x)-set(keys):
            if x[k]==y[k]=="":
                continue
            close(x[k],y[k])

def interval(diffs,row,fields):
    assert len(diffs)==32
    m=mean(diffs)
    radius=t.ppf(.975,31)*stdev(diffs)/math.sqrt(32)
    for x,k in zip([m,m-radius,m+radius],fields):
        close(x,row[k])

def shared():
    groups=defaultdict(dict)
    budgets=defaultdict(set)
    for r in read(DATA/'shared/all_results.csv'):
        scenario,seed,b,method=r['scenario'],int(r['seed']),r['budget_fraction'],r['method']
        key=scenario,seed,b,method
        task=int(r['task'])
        assert task not in groups[key]
        g=float(r['true_gap'])
        assert -1e-8<=g<=float(r['certificate'])+1e-8
        groups[key][task]=g
        cost=sum(int(r[k+'_episodes']) for k in ['provider','calibration','fitting'])
        assert cost==int(r['total_episodes'])<=int(r['budget'])
        budgets[key[:3]].add(int(r['budget']))
    assert len(groups)==4800 and all(set(x)==set(range(8)) for x in groups.values())
    assert len(budgets)==800 and all(len(x)==1 for x in budgets.values())
    endpoints=read(DATA/'shared/seed_endpoints.csv')
    assert len(endpoints)==len(groups)
    for r in endpoints:
        k=r['scenario'],int(r['seed']),r['budget_fraction'],r['method']
        close(r['task0_gap'],groups[k][0])
        close(r['worst_task_gap'],max(groups[k].values()))
    contrasts=read(DATA/'shared/paired_intervals.csv')
    contrasts=[r for r in contrasts if r['endpoint'].endswith('_gap')]
    assert len(contrasts)==375
    for r in contrasts:
        def endpoint(seed,method):
            x=groups[r['scenario'],seed,r['budget_fraction'],method]
            return {'task0_gap':x[0],'worst_task_gap':max(x.values()),
                    'mean_task_gap':mean(x.values())}[r['endpoint']]
        other=r['contrast'].split('-minus-')[1]
        d=[endpoint(i,'lp')-endpoint(i,other) for i in range(1000,1032)]
        interval(d,r,['mean_difference','ci95_low','ci95_high'])
    print('Appendix S: 38,400 records, matched budgets and 375 paired intervals verified.')

def conditional():
    run(STUDY/'summarize_mechanism_followup.py',DATA/'conditional','--output',OUT)
    compare(OUT/'followup_primary_contrasts.csv',DATA/'conditional/followup_primary_contrasts.csv',
            ['scenario','contrast'])
    print('Appendix T: 19,968 fixed-fit records and 12 Holm-adjusted contrasts verified.')

def lanes():
    data=DATA/'lanes'
    run(STUDY/'summarize_noisy_bottleneck.py',data,'--output',OUT/'lanes')
    compare(OUT/'lanes/primary_paired.csv',data/'primary_paired.csv',['scenario','contrast'])
    compare(OUT/'lanes/all_configurations.csv',data/'all_configurations.csv',['scenario','method'])
    by_arm=defaultdict(list)
    for r in read(data/'all_results.csv'):
        if float(r['budget_multiplier'])==5 and (r['method'],int(r['calibration_per_member'])) in {('equal',0),('lp',256)}:
            by_arm[r['scenario'],int(r['seed']),r['method']].append(float(r['true_gap']))
    ps=[]
    for r in read(data/'same_cover_posthoc.csv'):
        values=[[max(by_arm[r['setting'],s,arm]) for s in range(20000,20032)] for arm in ('lp','equal')]
        close(mean(values[0]),r['lp_mean'])
        close(mean(values[1]),r['equal_mean'])
        diffs=[a-b for a,b in zip(*values)]
        interval(diffs,r,['diff','low','high'])
        p=2*t.sf(abs(mean(diffs))*math.sqrt(32)/stdev(diffs),31)
        close(p,r['p'])
        ps.append((p,float(r['holm_four_posthoc'])))
    assert len(ps)==4
    previous=0
    for i,(p,adjusted) in enumerate(sorted(ps)):
        previous=max(previous,min(1,(4-i)*p))
        close(previous,adjusted)
    for panel,lo in [('original',20000),('holdout',20032)]:
        src=data/panel
        dst=OUT/panel
        dst.mkdir(exist_ok=True)
        shutil.copyfile(src/'completion.json',dst/'completion.json')
        for s in range(lo,lo+32):
            (dst/str(s)).mkdir(exist_ok=True)
            shutil.copyfile(src/str(s)/'case.json',dst/str(s)/'case.json')
        run(PAIR.parent/'noisy_mix_followup/summarize_mix.py',dst)
        for name,keys in [('primary',['comparator']),('summary',['method']),('per_seed',['method'])]:
            compare(dst/(name+'.csv'),src/(name+'.csv'),keys)
    for name,expected in [('lanes.csv',11),('holdout_attribution.csv',19)]:
        records=read(data/name)
        assert len(records)==96
        assert len({r['seed'] for r in records if int(r['empty_cells'])>0})==expected
    print('Appendix U: 12,288 records, 8 planned and 4 post hoc contrasts, and both mixture panels verified.')

def paired(replay):
    source=DATA/'paired'
    run(PAIR/'export_pairs.py', source/'buffers', OUT)
    compare(OUT/'paired_seeds.csv',source/'paired_seeds.csv',['seed'])
    compare(OUT/'paired_summary.csv',source/'paired_summary.csv',[])
    seeds=read(OUT/'paired_seeds.csv')
    assert len(seeds)==96
    for summary in read(source/'paired_summary.csv'):
        rows=[r for r in seeds if float(r['cap'])==float(summary['cap'])]
        assert {int(r['seed']) for r in rows}==set(range(20064,20096))
        for r in rows:
            cap=int(r['episode_cap'])
            assert cap==math.ceil((int(r['provider'])+int(r['calibration']))*float(r['cap']))
            assert 0<=cap-sum(int(r[k]) for k in ('provider','calibration','fitting'))<9
            close(float(r['lp_gap'])-float(r['greedy_gap']),r['diff'])
        for method in ('lp','greedy'):
            close(mean(float(r[method+'_gap']) for r in rows),summary[method])
            close(sum(int(r[method+'_empty_cells'])>0 for r in rows),summary[method+'_empty_seeds'])
        interval([float(r['diff']) for r in rows],summary,['lp_minus_greedy','ci_low','ci_high'])
    if replay:
        run(PAIR/'replay_mechanism.py',source/'buffers',OUT/'replay_mechanism.json')
    else:
        shutil.copyfile(source/'replay_mechanism.json',OUT/'replay_mechanism.json')
    shutil.copyfile(PAIR/'summarize_mechanism.py',OUT/'summarize_mechanism.py')
    run(OUT/'summarize_mechanism.py')
    compare(OUT/'mechanism_summary.csv',source/'mechanism_summary.csv',['metric'])
    compare(OUT/'mechanism_seeds.csv',source/'mechanism_seeds.csv',['seed','arm'])
    compare(OUT/'mechanism_matched_cells.csv',source/'mechanism_matched_cells.csv',['seed'])
    print('Appendix U.5: 96 seed-budget records, paired intervals and response diagnostics verified.')

def check_tables():
    """Match each reported gap to the corresponding unrounded statistic."""
    import re
    def table(name,folder='figures'):
        return (ROOT/'reference'/folder/(name+'.tex')).read_text(encoding='utf-8').splitlines()
    def split(line):
        return [s.strip().rstrip('\\') for s in line.split('&')]
    def numbers(cell):
        return [float(x) for x in re.findall(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)',cell)]
    def rounded(value,text,n):
        assert abs(float(value)-float(text)) <= .500001*10**-n,(value,text,n)
    names={'L6':'lock_H6_S2_l0','L10':'lock_H10_S2_l0','B6-.02':'branch_H6_S4_l0.02',
           'B6-.20':'branch_H6_S4_l0.2','B10-.02':'branch_H10_S4_l0.02'}
    methods=['lp','equal','greedy','l1','return','uniform_actions']
    group=defaultdict(list)
    for r in read(DATA/'shared/seed_endpoints.csv'):
        group[r['scenario'],1+float(r['budget_fraction']),r['method']].append(r)
    for panel,endpoint in [('task0','task0_gap'),('worst','worst_task_gap')]:
        count=0
        for line in table('shared_tasks_'+panel+'_all'):
            label,cap,*vals=split(line)+['']
            if label not in names:continue
            for method,x in zip(methods,vals):
                rows=group[names[label],float(cap),method]
                assert len(rows)==32
                rounded(1000*mean(float(r[endpoint]) for r in rows),x,3)
                count+=1
        assert count==150
    for line in table('shared_tasks_threshold'):
        row=split(line)
        if row[0] not in names:continue
        for m,x in zip(methods,row[1:]):
            k=sum(float(r['worst_task_gap'])<=.005 for r in group[names[row[0]],5,m])
            assert x==f'{k}/32'
    for line in table('shared_tasks_costs'):
        cells=split(line)
        if cells[0] not in names:continue
        def avg(field,m='lp'):
            return mean(float(r[field]) for r in group[names[cells[0]],5,m])
        for x,k in zip(cells[1:4],['provider_episodes','calibration_episodes','budget']):
            rounded(avg(k),x,0)
        rounded(100*avg('provider_episodes')/avg('budget'),numbers(cells[4])[0],2)
        rounded(avg('total_seconds'),cells[5],2)
        rounded(avg('total_seconds','uniform_actions'),cells[6],2)
    summary=json.loads((OUT/'followup_summary.json').read_text())['summary']
    labels={'LP':'lp','Greedy 256':'greedy','Greedy 4096':'greedy4096','Equal PCE':'equal',
            'LP blend':'stable','Oracle LP*':'oracle','Uniform actions':'uniform_actions'}
    count=0
    for line in table('mechanism_full'):
        if 'Fitting episodes/stage:' in line:fit=int(numbers(line)[-1])
        row=split(line)
        if row[0] not in labels:continue
        key=f'{labels[row[0]]}_cal{row[1]}_fit{fit}'
        for label,x in zip(['L10','B6-.20','B10-.02'],row[2:]):
            record=summary[names[label]][key]['worst_gap']
            v,se=numbers(x)
            rounded(record['mean'],v,6)
            rounded(record['se'],se,6)
            count+=1
    assert count==78
    vals={(r['scenario'],float(r['cap']),r['method'],int(r['calibration'])):float(r['mean_worst_gap'])
          for r in read(OUT/'lanes/all_configurations.csv')}
    order=[(m,c) for c in (256,64) for m in ('lp','greedy','greedy4096')]+[('equal',0),('uniform_actions',0)]
    count=0
    for line in table('noisy_budget_grid_rows'):
        cells=split(line)
        if cells[0] not in ('6','10'):continue
        scenario=f'noisy_H{cells[0]}_A{cells[1]}'
        for x,(m,c) in zip(cells[3:],order):
            rounded(1000*vals[scenario,float(cells[2]),m,c],x,2)
            count+=1
    assert count==96
    panel=None
    count=0
    for line in table('mix_panels','lanes'):
        cells=split(line)
        if cells[0] in ['Original','Independent']:
            panel='original' if cells[0]=='Original' else 'holdout'
            rows=read(OUT/panel/'summary.csv')
        if not panel or len(cells)!=6:continue
        for x,m in zip(cells[2:],['lp','greedy','uniform','mix10']):
            r=next(v for v in rows if v['method']==m and float(v['cap'])==float(cells[1]))
            gap,empty=numbers(x)
            rounded(r['mean_gap'],gap,6)
            close(r['empty_seeds'],empty)
            count+=1
    assert count==24
    lines=[split(line) for line in table('paired','lanes') if re.match(r'^\$\d',line)]
    assert len(lines)==3
    for row,r in zip(lines,read(DATA/'paired/paired_summary.csv')):
        close(numbers(row[0])[0],r['cap'])
        for x,k in zip(row[1:3],['lp','greedy']):
            gap,empty=numbers(x)
            rounded(r[k],gap,6)
            close(r[k+'_empty_seeds'],empty)
        for x,k in zip(numbers(row[3])+numbers(row[4]),['lp_minus_greedy','ci_low','ci_high']):
            rounded(r[k],x,6)
    print('Table checks passed for 504 gap entries in Appendices S, T and U.')


    # Tables 1, 17, 21, 22, 24, 26 and 28 are not part of the 504 gap cells.
    def check_value(cell, value):
        literal = cell.strip().strip('$')
        mantissa, sep, power = literal.partition(r'\times10')
        scale = 10.0 ** int(power.strip('^{}')) if sep else 1.0
        digits = len(mantissa.partition('.')[2])
        rounded(float(value) / scale, mantissa, digits)

    def check_contrast(row, record, scale, key='mean', pkey='holm_p'):
        point, limits, adjusted = row[-3:]
        if len(row) == 4:  # Table 24 combines the estimate and limits.
            point, limits = limits.split('[', 1)
            point = point.replace('\\', '').strip()
        check_value(point, scale * float(record[key]))
        bounds = limits.strip('$[]').split(',')
        assert len(bounds) == 2
        for shown, k in zip(bounds, ('low', 'high')):
            check_value(shown, scale * float(record[k]))
        check_value(adjusted, record[pkey])

    lane_caps = defaultdict(set)
    for r in read(DATA / 'lanes/all_results.csv'):
        if float(r['budget_multiplier']) == 5:
            lane_caps[r['scenario'], r['seed']].add(int(r['budget']))
    assert len(lane_caps) == 128 and all(len(v) == 1 for v in lane_caps.values())
    checked = 0
    for line in table('main_lanes'):
        cells = split(line)
        if cells[0] not in ('6', '10'):
            continue
        scenario = f'noisy_H{cells[0]}_A{cells[1]}'
        caps = [next(iter(v)) for (s, _), v in lane_caps.items() if s == scenario]
        assert len(caps) == 32 and len(cells) == 7
        check_value(cells[2], mean(caps) / 1e6)
        for x, (method, ncal) in zip(cells[3:], [order[0], order[1], *order[-2:]]):
            check_value(x, 1000 * vals[scenario, 5, method, ncal])
        checked += 1
    assert checked == 4

    failures = 0
    for line in table('shared_tasks_failures'):
        row = split(line)
        if row[0] not in names:
            continue
        def failed(method):
            return [int(r['optimizer_failures']) for r in group[names[row[0]], 5, method]]
        l1 = failed('l1')
        horizon = int(names[row[0]].split('_')[1][1:])
        assert list(map(int, row[1:4])) == [32*(horizon-2), sum(l1), sum(k > 0 for k in l1)]
        assert list(map(int, row[4].split('/'))) == [sum(failed(m)) for m in ('lp', 'greedy')]
        failures += 1
    assert failures == 5

    pairs = {(r['scenario'], r['contrast'], r['endpoint']): r
             for r in read(DATA / 'shared/paired_intervals.csv') if float(r['budget_fraction']) == 4}
    ids = {'Equal': 'equal', 'Greedy': 'greedy', r'$L_1^\dagger$': 'l1',
           'Return': 'return', 'Uniform': 'uniform_actions'}
    checked = 0
    for line in table('shared_tasks_paired_largest'):
        row = split(line)
        if row[0] not in names:
            continue
        contrast = 'lp-minus-' + ids[row[1]]
        worst = pairs[names[row[0]], contrast, 'worst_task_gap']
        first = pairs[names[row[0]], contrast, 'task0_gap']
        expected = [worst[k] for k in ('mean_difference','ci95_low','ci95_high')] + [first['mean_difference']]
        for value, shown in zip(expected, [row[2], *row[3].strip('[]').split(','), row[4]]):
            check_value(shown.strip(), 1000 * float(value))
        checked += 1
    assert checked == 25

    stages = defaultdict(list)
    for r in read(DATA / 'conditional/all_stages.csv'):
        stages[r['scenario'], r['method'], int(r['seed'])].append(r)
    lines = [split(line) for line in table('coverage_objectives') if line.startswith(('Binary ', 'Four-state '))]
    assert len(lines) == 5
    for row, scenario in zip(lines, names.values()):
        def stage_mean(method, metric):
            return mean(mean(float(x[metric]) for x in stages[scenario, method, seed])
                        for seed in range(1000, 1032))
        estimates = [stage_mean('lp', k) - stage_mean('greedy', k) for k in ('empirical_t','population_t')]
        estimates += [stage_mean(m, 'effective_support') for m in ('lp','greedy')]
        for shown, value in zip(row[1:], estimates):
            check_value(shown, value)

    followup = {(r['scenario'], r['contrast']): r for r in read(OUT / 'followup_primary_contrasts.csv')}
    scenario_labels = {'Binary 10': 'L10', 'Four-state 6, $.20$': 'B6-.20', 'Four-state 10, $.02$': 'B10-.02'}
    contrast_labels = {'LP 1024': 'more_calibration', 'Blend 64': 'stable_vs_lp',
                       'Greedy 4096': 'greedy4096_vs_lp', 'LP 64': 'lp_vs_uniform'}
    for line in table('mechanism_primary'):
        row = split(line)
        if row[0] in scenario_labels:
            key = names[scenario_labels[row[0]]], contrast_labels[row[1].split(' $-$ ')[0]]
            check_contrast(row, followup.pop(key), 1)
    assert not followup
    planned = {(r['scenario'], r['contrast']): r for r in read(OUT / 'lanes/primary_paired.csv')}
    for line in table('noisy_primary_rows'):
        row = split(line)
        if row[0] in ('6', '10'):
            arm = {'Greedy': 'greedy', 'Uniform': 'uniform_actions'}[row[2]]
            key = f'noisy_H{row[0]}_A{row[1]}', 'lp_minus_' + arm
            check_contrast(row, planned.pop(key), 1000)
    assert not planned
    panels = {(name, r['comparator']): r for name in ('original', 'holdout')
              for r in read(OUT / name / 'primary.csv')}
    for line in table('mix_intervals', 'lanes'):
        row = split(line)
        if len(row) != 5 or row[1] not in ('LP', 'Greedy', 'Uniform'):
            continue
        if row[0]:
            panel = {'Original': 'original', 'Independent': 'holdout'}[row[0]]
        check_contrast(row, panels.pop((panel, row[1].lower())), 1, 'diff', 'holm')
    assert not panels
    print('Additional checks passed for Tables 1, 17, 21, 22, 24, 26 and 28.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Refit 512 models from matched-panel histograms')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    shared()
    conditional()
    lanes()
    paired(args.replay)
    check_tables()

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
        for k in set(x)-set(keys):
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
    seeds=read(source/'paired_seeds.csv')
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
    shutil.copyfile(source/'paired_seeds.csv',OUT/'paired_seeds.csv')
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

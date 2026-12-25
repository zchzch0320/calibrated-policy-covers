"""Audit complete ledgers and produce the eight fixed paired comparisons."""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t

def stats(xs):
    x=np.asarray(xs,float);n=len(x);m=float(x.mean())
    if n<2:return dict(n=n,mean=m,low=None,high=None,p=None)
    se=float(x.std(ddof=1)/np.sqrt(n))
    z=float(t.ppf(.975,n-1))*se
    p=float(2*t.sf(abs(m/se),n-1)) if se else float(m==0)
    return dict(n=n,mean=m,low=m-z,high=m+z,p=p)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();root=a.root;out=a.output;out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((root/'protocol.json').read_text());done=json.loads((root/'completion.json').read_text())
    if done['failures'] or done['completed_cases']!=done['expected_cases']:
        (out/'incomplete.json').write_text(json.dumps(done,indent=2))
        raise SystemExit('Incomplete formal grid: failures retained; no complete-grid inference.')
    with (root/'all_results.csv').open() as f:rows=list(csv.DictReader(f))
    seeds=protocol['seeds'];tasks=set(protocol['tasks']);caps=protocol['budget_multipliers']
    variants=[tuple(x) for x in protocol['variants']];primary_cal=max(n for _,n in variants)
    scenarios={f'noisy_H{h}_A{a}':(h,a) for h,a in protocol['scenarios']}
    assert done['expected_cases']==len(seeds)*len(scenarios)
    assert len(rows)==done['rows']==len(seeds)*len(tasks)*len(caps)*len(variants)*len(scenarios)
    groups=defaultdict(list);ledger=defaultdict(set)
    for r in rows:
        s=r['scenario'];h,_=scenarios[s];seed=int(r['seed']);method=r['method'];cal=int(r['calibration_per_member'])
        c=float(r['budget_multiplier']);budget,provider,cc,fit,total=[int(r[k]) for k in ['budget','provider_episodes','calibration_episodes','fitting_episodes','total_episodes']]
        assert provider+cc+fit==total and 0<=budget-total<h-1 and fit==(h-1)*int(r['fit_per_stage'])
        assert seed in seeds and (method,cal) in variants and c in caps
        if method=='uniform_actions':assert provider==cc==0
        if method=='equal':assert cc==0
        assert math.isfinite(float(r['true_gap'])) and -1e-8<=float(r['true_gap'])<=float(r['certificate'])+1e-8
        ledger[s,seed,c].add(budget);groups[s,seed,method,cal,c].append(r)
    assert all(len(b)==1 for b in ledger.values())
    endpoints={}
    for key,rs in groups.items():
        assert len(rs)==len(tasks) and {int(r['task']) for r in rs}==tasks
        r=rs[0]
        endpoints[key]=dict(worst_gap=max(float(v['true_gap']) for v in rs),coverage=float(r['coverage']),
            total_seconds=float(r['total_seconds']),total_episodes=int(r['total_episodes']),
            provider_episodes=int(r['provider_episodes']),calibration_episodes=int(r['calibration_episodes']),
            fitting_episodes=int(r['fitting_episodes']),optimizer_fallbacks=int(r['optimizer_failures']),
            provider_fallbacks=int(r['provider_fallback_stages']))
    summaries=[];pairs=[]
    for s in scenarios:
        for method,cal in variants:
            for c in caps:
                es=[endpoints[s,i,method,cal,c] for i in seeds]
                summary=dict(scenario=s,method=method,calibration=cal,cap=c)
                for metric in es[0]:summary['mean_'+metric]=float(np.mean([e[metric] for e in es]))
                summaries.append(summary)
        for method,cal in [('greedy',primary_cal),('uniform_actions',0)]:
            diffs=[endpoints[s,i,'lp',primary_cal,max(caps)]['worst_gap']-
                   endpoints[s,i,method,cal,max(caps)]['worst_gap'] for i in seeds]
            pairs.append(dict(scenario=s,contrast='lp_minus_'+method,**stats(diffs)))
    if protocol['mode']=='formal':
        assert len(pairs)==8 and len(seeds)==32
        prev=0
        for j,r in enumerate(sorted(pairs,key=lambda x:x['p'])):
            prev=max(prev,min(1.,(len(pairs)-j)*r['p']));r['holm_p']=prev
    write_csv(out/'all_configurations.csv',summaries);write_csv(out/'primary_paired.csv',pairs)
    (out/'validation.json').write_text(json.dumps(dict(source_hash=protocol['source_hash'],rows=len(rows),
        completed_cases=done['completed_cases'],failures=done['failures'],family=len(pairs),
        statistic='Per-seed max over four tasks; LP minus comparator; paired t intervals and two-sided tests, primary family Holm adjusted.'),indent=2))
    print('Validated',len(rows),'rows;',len(summaries),'configurations;',len(pairs),'planned contrasts.')

if __name__=='__main__':main()

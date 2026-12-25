"""Validate and summarize the complete fixed-fit follow-up, never partial runs."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t


def stats(x):
    x=np.asarray(x,float); n=len(x); se=float(x.std(ddof=1)/np.sqrt(n)); mean=float(x.mean())
    radius=float(t.ppf(.975,n-1))*se
    p=float(2*t.sf(abs(mean/se),n-1)) if se else (1. if mean==0 else 0.)
    return dict(n=n,mean=mean,se=se,low=mean-radius,high=mean+radius,p=p)


def main():
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--output',required=True)
    args=p.parse_args();root=Path(args.root);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    completion=json.loads((root/'completion.json').read_text())
    assert completion['expected']==completion['completed']==96 and not completion['failures']
    protocol=json.loads((root/'protocol.json').read_text())
    with (root/'all_results.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==19968
    groups=defaultdict(list)
    for r in rows:
        for k in ['seed','calibration_per_member','fit_per_stage','task','provider_episodes',
                  'calibration_episodes','fitting_episodes','privileged']:r[k]=int(r[k])
        for k in ['true_gap','br_residual_sum','certificate','sampling_mse_sum','coverage']:
            r[k]=float(r[k]);assert np.isfinite(r[k])
        assert -1e-8<=r['true_gap']<=r['certificate']+1e-8
        assert r['fitting_episodes']==(9 if 'H10' in r['scenario'] else 5)*r['fit_per_stage']
        groups[r['scenario'],r['seed'],r['method'],r['calibration_per_member'],r['fit_per_stage']].append(r)
    endpoints={}
    for key,rs in groups.items():
        assert len(rs)==8 and {r['task'] for r in rs}==set(range(8))
        endpoints[key]=dict(worst_gap=max(r['true_gap'] for r in rs),
            task0_gap=next(r['true_gap'] for r in rs if r['task']==0),
            worst_br=max(r['br_residual_sum'] for r in rs),coverage=rs[0]['coverage'])
    scenarios=sorted(set(k[0] for k in groups));summary={};paired=[]
    for s in scenarios:
        summary[s]={}
        for method,cal,n in sorted(set(k[2:] for k in groups if k[0]==s)):
            values=[endpoints[s,seed,method,cal,n] for seed in range(1000,1032)]
            summary[s][f'{method}_cal{cal}_fit{n}']={metric:stats([v[metric] for v in values]) for metric in values[0]}
        for label,first,second in [
            ('more_calibration',('lp',1024),('lp',64)),
            ('stable_vs_lp',('stable',64),('lp',64)),
            ('greedy4096_vs_lp',('greedy4096',64),('lp',64)),
            ('lp_vs_uniform',('lp',64),('uniform_actions',0))]:
            x=[endpoints[(s,seed)+first+(65536,)]['worst_gap']-endpoints[(s,seed)+second+(65536,)]['worst_gap'] for seed in range(1000,1032)]
            paired.append(dict(scenario=s,contrast=label,**stats(x)))
    previous=0.
    for i,r in enumerate(sorted(paired,key=lambda r:r['p'])):
        previous=max(previous,min(1.,(len(paired)-i)*r['p']));r['holm_p']=previous
    report=dict(protocol=protocol,completion=completion,validated_rows=len(rows),summary=summary,primary_contrasts=paired)
    (out/'followup_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'followup_primary_contrasts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    for r in paired: print(r)


if __name__=='__main__':main()

"""Regenerate every scan/reuse summary and paper figure from retained rows."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'lp':'LP','greedy':'Greedy','l1':r'$L_1$','event_max':'Event max',
       'event_subset':'Event subset','equal':'Equal PCE','uniform_actions':'Uniform actions'}
ORDER=list(NAMES)
METRICS=['true_gap','coverage_ratio','br_residual_sum','br_plus_residual','br_minus_residual',
         'sampling_mse_sum','total_episodes','total_seconds','provider_episodes','calibration_episodes',
         'fit_episodes','certificate','overhead_seconds','collection_seconds','all_task_fitting_seconds']


def read_rows(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8')))
    for r in rows:
        for k in ['H','seed','n_cal','n_reference','n_fit_per_stage','threshold_failures','provider_fallback_stages']:
            r[k]=int(r[k])
        for k in METRICS:r[k]=float(r[k])
    return rows


def stats(values):
    v=np.asarray(values,dtype=float); n=len(v); mean=float(v.mean())
    se=float(v.std(ddof=1)/np.sqrt(n)) if n>1 else 0.
    radius=float(t.ppf(.975,n-1)*se) if n>1 else 0.
    return dict(n=n,mean=mean,se=se,ci95=[mean-radius,mean+radius])


def summarize(rows,keys):
    groups={}
    for row in rows:groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    return [{**dict(zip(keys,key)),**{metric:stats([r[metric] for r in group]) for metric in METRICS}}
            for key,group in sorted(groups.items())]


def pm(metric):return '$'+f"{metric['mean']:.5f}\\pm{metric['se']:.5f}"+'$'


def milli_pm(metric):return '$'+f"{1000*metric['mean']:.2f}\\pm{1000*metric['se']:.2f}"+'$'


def longtable_start(caption,label,columns,header):
    return ['\\begin{center}\\small',f'\\begin{{longtable}}{{{columns}}}',
            '\\caption{'+caption+'}\\label{'+label+'}\\\\',
            '\\toprule',header+' \\\\','\\midrule\\endfirsthead',
            '\\toprule',header+' \\\\','\\midrule\\endhead']


def write_tables(fig,scan,reuse,worst):
    lines=[]
    for ref in sorted(set(r['n_reference'] for r in scan)):
        for allocation in ['total_budget','equal_fit']:
            title='Complete budget' if allocation=='total_budget' else 'Equal fitting counts'
            lines+=longtable_start(f'{title}, reference allocation {ref:,}, eight seeds. '
                'Errors are standard errors; BR is the sum of the two best-response Bellman residuals. '
                'Episodes are in thousands; times include all charged training operations.',
                f'tab:scan-{ref}-{allocation.replace("_","-")}',r'@{}lrcccrr@{}',
                r'Method & $n_{\rm cal}$ & Coverage & Gap & BR & Episodes & Seconds')
            selected=[r for r in scan if r['n_reference']==ref and r['allocation']==allocation]
            selected.sort(key=lambda r:(ORDER.index(r['method']),r['n_cal']))
            for r in selected:
                lines.append(f"{NAMES[r['method']]} & {r['n_cal']} & {r['coverage_ratio']['mean']:.3f} & "+
                    pm(r['true_gap'])+' & '+pm(r['br_residual_sum'])+
                    f" & {r['total_episodes']['mean']/1000:.1f} & {r['total_seconds']['mean']:.2f} \\\\")
            lines+=['\\bottomrule','\\end{longtable}','\\end{center}','']
    (fig/'calibration_scan_all.tex').write_text('\n'.join(lines),encoding='utf-8')
    lines=[]
    for ref in sorted(set(r['n_reference'] for r in reuse)):
        lines+=longtable_start(f'Shared-data reward tasks at reference allocation {ref:,}, eight seeds. '
            'Every method pays once for its own collection and for all three fits. '
            'Worst gap is maximized over tasks before averaging over seeds. All gaps are in units of $10^{-3}$.',
            f'tab:reuse-{ref}',r'@{}lccccr@{}',
            r'Method & Success & Failure & Tradeoff & Worst & Seconds')
        for method in ORDER:
            groups=[next(r for r in reuse if r['n_reference']==ref and r['method']==method and r['task']==task)
                    for task in ['success','failure','action_tradeoff']]
            w=next(r for r in worst if r['n_reference']==ref and r['method']==method)
            lines.append(NAMES[method]+' & '+' & '.join(milli_pm(g['true_gap']) for g in groups)+
                         ' & '+milli_pm(w['true_gap'])+f" & {w['total_seconds']['mean']:.2f} \\\\")
        lines+=['\\bottomrule','\\end{longtable}','\\end{center}','']
    (fig/'calibration_reuse_all.tex').write_text('\n'.join(lines),encoding='utf-8')
    ref=max(r['n_reference'] for r in worst)
    lines=[r'\begin{tabular}{@{}lcr@{}}',r'\toprule',r'Method & Worst-task gap & Seconds \\',r'\midrule']
    for method in ['lp','greedy','l1','equal','uniform_actions']:
        r=next(r for r in worst if r['method']==method and r['n_reference']==ref)
        lines.append(NAMES[method]+' & '+pm(r['true_gap'])+f" & {r['total_seconds']['mean']:.2f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (fig/'calibration_reuse_main.tex').write_text('\n'.join(lines),encoding='utf-8')


def plot_scan(fig,scan):
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.titlesize':9,
                         'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42})
    ref=max(r['n_reference'] for r in scan)
    colors={'lp':'#1864ab','greedy':'#e67700','l1':'#2b8a3e','equal':'#6741d9','uniform_actions':'#555555'}
    for name,panels in [('calibration_scan_budget',[('total_budget','true_gap','Complete budget'),
                                                    ('equal_fit','true_gap','Equal fitting counts')]),
                        ('calibration_scan_mechanism',[('total_budget','coverage_ratio','Coverage'),
                             ('equal_fit','br_residual_sum','Best-response residual'),
                             ('equal_fit','sampling_mse_sum',r'Sampling MSE ($10^{-5}$)')])]:
        f,axes=plt.subplots(1,len(panels),figsize=(6.6,2.55),squeeze=False)
        for ax,(allocation,metric,title) in zip(axes[0],panels):
            scale=1e5 if metric=='sampling_mse_sum' else 1.
            for method in ['lp','greedy','l1','equal','uniform_actions']:
                selected=sorted([r for r in scan if r['n_reference']==ref and r['allocation']==allocation and r['method']==method],
                                key=lambda r:r['n_cal'])
                if method in ['equal','uniform_actions']:
                    ax.axhline(scale*selected[0][metric]['mean'],color=colors[method],ls='--' if method=='equal' else ':',
                               label=NAMES[method],lw=1.4)
                else:
                    xs=np.asarray([r['n_cal'] for r in selected]); means=scale*np.asarray([r[metric]['mean'] for r in selected])
                    errors=scale*np.asarray([r[metric]['se'] for r in selected])
                    ax.errorbar(xs,means,yerr=errors,color=colors[method],label=NAMES[method],marker='o',ms=3,capsize=2,lw=1.2)
            ax.set_xscale('log',base=2);ax.set_xticks([16,32,64,128]);ax.set_xticklabels(['16','32','64','128'])
            ax.set_xlabel('Calibration / member');ax.set_title(title);ax.grid(alpha=.15)
            ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3),useMathText=True)
        axes[0,0].set_ylabel('Nash gap' if name.endswith('budget') else 'Metric value')
        handles,labels=axes[0,0].get_legend_handles_labels()
        f.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.02),ncol=5,frameon=False)
        f.tight_layout(rect=(0,0,1,.90),pad=.5)
        f.savefig(fig/(name+'.pdf'),bbox_inches='tight',metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None})
        f.savefig(fig/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(f)


def export(data,fig,output):
    data=Path(data); fig=Path(fig);output=Path(output)
    fig.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
    scan_rows=read_rows(data/'scan/all_results.csv'); reuse_rows=read_rows(data/'reuse/all_results.csv')
    scan=summarize(scan_rows,['method','n_cal','n_reference','allocation'])
    reuse=summarize(reuse_rows,['method','n_reference','task'])
    grouped={}
    for r in reuse_rows:grouped.setdefault((r['seed'],r['method'],r['n_reference']),[]).append(r)
    worst_rows=[]
    for group in grouped.values():
        row=dict(group[0]);row['true_gap']=max(r['true_gap'] for r in group)
        row['br_residual_sum']=max(r['br_residual_sum'] for r in group)
        worst_rows.append(row)
    worst=summarize(worst_rows,['method','n_reference'])
    paired=[]
    for allocation in ['total_budget','equal_fit']:
        for ref in sorted(set(r['n_reference'] for r in scan_rows)):
            for ncal in [16,32,64,128]:
                lp={r['seed']:r for r in scan_rows if r['method']=='lp' and r['n_cal']==ncal and r['n_reference']==ref and r['allocation']==allocation}
                for comparator in ['greedy','l1','event_max','event_subset','equal','uniform_actions']:
                    other={r['seed']:r for r in scan_rows if r['method']==comparator and r['n_cal']==(0 if comparator in ['equal','uniform_actions'] else ncal)
                           and r['n_reference']==ref and r['allocation']==allocation}
                    assert lp.keys()==other.keys()
                    paired.append(dict(phase='scan',allocation=allocation,n_reference=ref,n_cal=ncal,comparator=comparator,
                        gap_difference=stats([lp[k]['true_gap']-other[k]['true_gap'] for k in lp]),
                        br_difference=stats([lp[k]['br_residual_sum']-other[k]['br_residual_sum'] for k in lp])))
    for ref in sorted(set(r['n_reference'] for r in worst_rows)):
        lp={r['seed']:r for r in worst_rows if r['method']=='lp' and r['n_reference']==ref}
        for comparator in ORDER[1:]:
            other={r['seed']:r for r in worst_rows if r['method']==comparator and r['n_reference']==ref}
            paired.append(dict(phase='reuse',n_reference=ref,comparator=comparator,
                               gap_difference=stats([lp[k]['true_gap']-other[k]['true_gap'] for k in lp])))
    summary=dict(scan_rows=len(scan_rows),reuse_rows=len(reuse_rows),scan=scan,reuse=reuse,worst_task=worst,paired=paired,
                 intervals='Descriptive paired Student 95% intervals without multiple-comparison correction.')
    (output/'paper_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    hashes={p.relative_to(data).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [data/'protocol.json',data/'scan/all_results.csv',data/'reuse/all_results.csv']}
    (output/'input_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8')
    write_tables(fig,scan,reuse,worst);plot_scan(fig,scan)
    print(json.dumps(dict(scan_rows=len(scan_rows),reuse_rows=len(reuse_rows),scan_groups=len(scan),reuse_groups=len(reuse))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True)
    parser.add_argument('--figures',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();export(args.input,args.figures,args.output)

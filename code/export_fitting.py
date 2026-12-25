"""Regenerate paper figures, tables, and summaries from completed raw runs."""
import csv,json,hashlib,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/fitting_routes'
OUTPUT=ROOT/'derived/fitting_routes'
OUTPUT.mkdir(parents=True,exist_ok=True)
FIG=ROOT/'derived/figures';FIG.mkdir(parents=True,exist_ok=True)


def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def stat(rows,key='true_gap'):
    x=[float(r[key]) for r in rows]
    return dict(mean=statistics.mean(x),se=statistics.stdev(x)/len(x)**.5,n=len(x))


def tex_stat(v):return '$%.4f\\pm%.4f$'%(v['mean'],v['se'])


def select(rows,**conditions):return [r for r in rows if all(str(r[k])==str(v) for k,v in conditions.items())]


def style(ax):
    ax.grid(alpha=.18)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    ax.set_xlabel('Total environment episodes')
    ax.set_ylabel('True Nash gap')


def main():
    library=read_csv(DATA/'library/all_results.csv')
    pce=read_csv(DATA/'main/all_results.csv')
    controls=json.loads((DATA/'controls/summary.json').read_text())
    assert len(library)==432 and len(pce)==288
    assert len({(r['M'],r['seed'],r['cover'],r['total_episodes']) for r in library})==432
    assert len({(r['H'],r['seed'],r['cover'],r['method'],r['n_reference']) for r in pce})==288
    assert all(0<=int(r['budget_target'])-int(r['total_episodes'])<2*(int(r['H'])-1) for r in pce)
    summary=dict(library=[],pce=[],coverage=[],controls={})
    for m in [8,32,128]:
        for budget in [8192,32768,131072]:
            for name in ['learned_library','uniform_library','uniform_actions']:
                group=select(library,M=m,total_episodes=budget,cover=name)
                assert len(group)==16
                summary['library'].append(dict(M=m,budget=budget,cover=name,**stat(group),
                    seconds=stat(group,'total_seconds')['mean'],calibration=int(group[0]['calibration_episodes'])))
    for h in [6,10]:
        for n in [1024,4096,16384]:
            for method in ['model','real']:
                for name in ['pce_learned','pce_equal','uniform']:
                    group=select(pce,H=h,n_reference=n,method=method,cover=name)
                    assert len(group)==8
                    summary['pce'].append(dict(H=h,n_reference=n,method=method,cover=name,**stat(group),
                         budget=stat(group,'budget_target')['mean'],episodes=stat(group,'total_episodes')['mean'],
                         seconds=stat(group,'total_seconds')['mean']))
        records=[json.loads(path.read_text()) for path in (DATA/'main').glob(f'case_H{h}_*.json')]
        assert len(records)==8
        summary['coverage'].append(dict(H=h,equal=statistics.mean(d['evaluated']['equal']['weighted_min_ratio'] for d in records),
            learned=statistics.mean(d['evaluated']['learned']['weighted_min_ratio'] for d in records),
            pce_episodes=statistics.mean(d['pce']['pce_episodes'] for d in records),
            calibration_episodes=statistics.mean(d['calibration']['calibration_episodes'] for d in records)))
    mechanism=[r for group in controls['mechanism'] for r in group]
    summary['controls']['reward']=stat(controls['reward'])
    summary['controls']['mechanism']=[]
    for method,draws in [('model',1),('model',4),('model',16),('real',0)]:
        group=select(mechanism,method=method,pseudo_draws=draws)
        assert len(group)==6
        summary['controls']['mechanism'].append(dict(method=method,draws=draws,**stat(group),
            post_episodes=stat(group,'post_episodes')['mean'],post_seconds=stat(group,'post_seconds')['mean'],
            total_episodes=stat(group,'total_episodes')['mean']))
    plt.rcParams.update({'font.size':10,'axes.labelsize':10,'axes.titlesize':10,
                         'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#0072B2','#D55E00','#009E73'];markers=['o','s','^']
    fig,axes=plt.subplots(1,2,figsize=(6.1,2.5))
    for ax,m in zip(axes,[8,128]):
        for name,label,color,marker in zip(['learned_library','uniform_library','uniform_actions'],
                  ['Learned library weights','Uniform library','Uniform actions'],colors,markers):
            points=[r for r in summary['library'] if r['M']==m and r['cover']==name]
            ax.errorbar([r['budget'] for r in points],[r['mean'] for r in points],yerr=[r['se'] for r in points],
                        label=label,color=color,marker=marker,capsize=2,linewidth=1.5,markersize=4)
        ax.set_xscale('log',base=2);ax.set_xticks([8192,32768,131072]);ax.set_xticklabels(['8,192','32,768','131,072'])
        ax.set_title(f'Library size M = {m}');style(ax);ax.set_ylim(bottom=0)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.04),frameon=False)
    fig.tight_layout(rect=(0,0,1,.92),pad=.45)
    fig.savefig(FIG/'learned_library_budget.pdf',bbox_inches='tight',metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None})
    fig.savefig(FIG/'learned_library_budget.png',dpi=180,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.1,2.5))
    for ax,method,title in zip(axes,['model','real'],['Model + pseudo-successor PE','Real-successor fitted minimax']):
        for name,label,color,marker in zip(['pce_learned','pce_equal','uniform'],
               ['PCE, learned weights','PCE, equal weights','Uniform actions'],colors,markers):
            points=[r for r in summary['pce'] if r['H']==10 and r['method']==method and r['cover']==name]
            ax.errorbar([r['budget']/1e6 for r in points],[r['mean'] for r in points],yerr=[r['se'] for r in points],
                        label=label,color=color,marker=marker,capsize=2,linewidth=1.5,markersize=4)
        style(ax);ax.set_xlabel('Total environment budget (millions)');ax.set_title(title);ax.set_ylim(bottom=0)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.04),frameon=False)
    fig.tight_layout(rect=(0,0,1,.92),pad=.45)
    fig.savefig(FIG/'learned_pce_budget.pdf',bbox_inches='tight',metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None})
    fig.savefig(FIG/'learned_pce_budget.png',dpi=180,bbox_inches='tight');plt.close(fig)
    lines=[r'\begin{tabular}{rrccc}',r'\toprule',r'$M$ & Episodes & Learned mixture & Uniform library & Uniform actions \\',r'\midrule']
    for m in [8,32,128]:
        for budget in [8192,32768,131072]:
            values=[next(r for r in summary['library'] if r['M']==m and r['budget']==budget and r['cover']==name)
                    for name in ['learned_library','uniform_library','uniform_actions']]
            lines.append(f'{m} & {budget:,} & '+' & '.join(map(tex_stat,values))+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (FIG/'mixture_library_table.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{tabular}{rrlrccc}',r'\toprule',r'$H$ & $n$ & Fit & Budget & Learned PCE & Equal PCE & Uniform \\',r'\midrule']
    for h in [6,10]:
        for n in [1024,4096,16384]:
            for method in ['model','real']:
                values=[next(r for r in summary['pce'] if r['H']==h and r['n_reference']==n and r['method']==method and r['cover']==name)
                        for name in ['pce_learned','pce_equal','uniform']]
                lines.append(f'{h} & {n:,} & {method} & {values[0]["budget"]:,.0f} & '+' & '.join(map(tex_stat,values))+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (FIG/'mixture_pce_table.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Labels & Draws/context & Fit episodes & Fit seconds & Nash gap \\',r'\midrule']
    for r in summary['controls']['mechanism']:
        lines.append(f'{r["method"]} & {r["draws"]} & {r["post_episodes"]:,.0f} & {r["post_seconds"]:.3f} & '+tex_stat(r)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (FIG/'mixture_mechanism_table.tex').write_text('\n'.join(lines)+'\n')
    # Paired differences retain the common cover/seed rather than treating runs as independent.
    summary['paired_pce']=[]
    for h in [6,10]:
        for n in [1024,4096,16384]:
            for method in ['model','real']:
                a={int(r['seed']):float(r['true_gap']) for r in select(pce,H=h,n_reference=n,method=method,cover='pce_learned')}
                b={int(r['seed']):float(r['true_gap']) for r in select(pce,H=h,n_reference=n,method=method,cover='pce_equal')}
                difference=[dict(true_gap=a[s]-b[s]) for s in sorted(a)]
                summary['paired_pce'].append(dict(H=h,n_reference=n,method=method,**stat(difference)))
    (OUTPUT/'paper_summary.json').write_text(json.dumps(summary,indent=2))
    hashed={p.relative_to(DATA).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for sub in ['main','library','controls']
            for p in sorted((DATA/sub).glob('*')) if p.is_file()}
    (OUTPUT/'paper_input_sha256.json').write_text(json.dumps(hashed,indent=2))
    print(json.dumps(dict(main_rows=len(pce),library_rows=len(library),control_rows=12+len(mechanism),
                         output='derived/figures',reward=summary['controls']['reward']),indent=2))


if __name__=='__main__':main()

"""Regenerate the figures and full tables from completed formal runs."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/current'
OUTPUT=ROOT/'derived/current'
OUTPUT.mkdir(parents=True,exist_ok=True)
FIG=ROOT/'derived/figures';FIG.mkdir(parents=True,exist_ok=True)
SOURCES=dict(public='public',unknown='unknown',pce='pce')
NAMES=dict(lp='LP',equal='Uniform library',public_best='Public best',public_endpoints='Public endpoints',
           uniform_actions='Uniform actions',event_max='Event max',event_subset='Event subset',greedy='Greedy',
           return_best='Empirical return',fixed_first='Fixed first')
COLORS=dict(lp='#0072B2',equal='#D55E00',public_best='#009E73',public_endpoints='#CC79A7',
            uniform_actions='#555555',event_max='#E69F00',event_subset='#AA4499',greedy='#009E73',
            return_best='#CC79A7',fixed_first='#444444')

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def select(rows,**args):return [r for r in rows if all(str(r[k])==str(v) for k,v in args.items())]

def stat(rows,key):
    x=[float(r[key]) for r in rows]
    return dict(mean=statistics.mean(x),se=statistics.stdev(x)/len(x)**.5,n=len(x))

def cell(value):return '$%.4f\\pm%.4f$'%(value['mean'],value['se'])

def main(partial=False):
    summary=dict(groups=[],paired=[],status='complete');raw={}
    for kind,expected in [('public',720),('unknown',1008),('pce',288)]:
        path=DATA/SOURCES[kind]/'all_results.csv'
        if not path.exists():
            if not partial:raise FileNotFoundError(path)
            summary['status']='partial';continue
        rows=read(path);raw[kind]=rows
        assert len(rows)==expected
        key='n_reference' if kind=='pce' else 'budget'
        dimension='H' if kind=='pce' else 'M'
        assert len({(r[dimension],r['seed'],r[key],r['method']) for r in rows})==expected
        for r in rows:
            overhead=int(r['calibration_episodes'])+int(r.get('provider_episodes',0))
            assert int(r['total_episodes'])==overhead+int(r['fit_episodes'])
            assert 0<=int(r['budget'])-int(r['total_episodes'])<(int(r['H'])-1 if kind=='pce' else 1)
        for dim in sorted({int(r[dimension]) for r in rows}):
            for allocation in sorted({int(r[key]) for r in rows}):
                for method in sorted({r['method'] for r in rows}):
                    g=select(rows,**{dimension:dim,key:allocation,'method':method})
                    assert len(g)==(8 if kind=='pce' else 16)
                    summary['groups'].append(dict(kind=kind,dimension=dim,allocation=allocation,method=method,
                        gap=stat(g,'true_gap'),coverage=stat(g,'coverage_ratio'),seconds=stat(g,'total_seconds'),
                        budget=stat(g,'budget')['mean'],episodes=stat(g,'total_episodes')['mean'],
                        calibration=stat(g,'calibration_episodes')['mean'],
                        provider=stat(g,'provider_episodes')['mean'] if kind=='pce' else 0))
                lp={r['seed']:float(r['true_gap']) for r in select(rows,**{dimension:dim,key:allocation,'method':'lp'})}
                for method in sorted({r['method'] for r in rows}-{'lp'}):
                    g=select(rows,**{dimension:dim,key:allocation,'method':method})
                    diffs=[lp[r['seed']]-float(r['true_gap']) for r in g]
                    mean=statistics.mean(diffs);se=statistics.stdev(diffs)/len(diffs)**.5
                    critical=2.364624251 if len(diffs)==8 else 2.131449546
                    summary['paired'].append(dict(kind=kind,dimension=dim,allocation=allocation,comparator=method,
                        mean=mean,se=se,n=len(diffs),ci95=[mean-critical*se,mean+critical*se]))
    def get(kind,dim,allocation,method):
        return next(g for g in summary['groups'] if (g['kind'],g['dimension'],g['allocation'],g['method'])==(kind,dim,allocation,method))
    def longtable(kind,header,rows,columns,caption,label):
        lines=[r'\begingroup\small',r'\setlength{\tabcolsep}{3pt}',
               r'\begin{longtable}{'+columns+'}',
               r'\caption{'+caption+r'}\label{'+label+r'}\\',r'\toprule',header,r'\midrule',r'\endfirsthead',
               r'\multicolumn{'+str(len(columns))+r'}{c}{\tablename\ \thetable\ continued}\\',
               r'\toprule',header,r'\midrule',r'\endhead',
               r'\midrule\multicolumn{'+str(len(columns))+r'}{r}{Continued on next page}\\',r'\endfoot',
               r'\bottomrule',r'\endlastfoot']+rows+[r'\end{longtable}',r'\endgroup']
        (FIG/f'structure_{kind}_all.tex').write_text('\n'.join(lines)+'\n')
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':7,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(6.2,2.55))
    for ax,kind,methods,title in zip(axes,['public','unknown'],
        [['lp','equal','public_best','public_endpoints','uniform_actions'],
         ['lp','greedy','event_max','equal','return_best']],
        ['Public entrance, M = 128','Unknown entrance, M = 128']):
        for method in methods:
            points=[get(kind,128,b,method) for b in [8192,32768,131072]]
            ax.errorbar([p['budget'] for p in points],[p['gap']['mean'] for p in points],
                yerr=[p['gap']['se'] for p in points],color=COLORS[method],marker='o',markersize=3,
                capsize=2,linewidth=1.2,label=NAMES[method])
        ax.set_xscale('log',base=2);ax.set_xticks([8192,32768,131072]);ax.set_xticklabels(['8,192','32,768','131,072'])
        ax.set_xlabel('Total environment episodes');ax.set_title(title);ax.grid(alpha=.15)
        ax.set_ylim(bottom=0);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.legend(loc='upper right',frameon=False,handlelength=1.6)
    axes[0].set_ylabel('True Nash gap');fig.tight_layout(pad=.6)
    fig.savefig(FIG/'structure_library_budget.pdf',bbox_inches='tight',metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None});fig.savefig(FIG/'structure_library_budget.png',dpi=180,bbox_inches='tight');plt.close(fig)
    if 'pce' in raw:
        methods=['lp','greedy','event_max','event_subset','equal','uniform_actions']
        fig,axes=plt.subplots(1,2,figsize=(6.2,2.55))
        bars=[get('pce',10,16384,m) for m in methods]
        axes[0].bar(range(len(methods)),[g['coverage']['mean'] for g in bars],
                    yerr=[g['coverage']['se'] for g in bars],color=[COLORS[m] for m in methods],capsize=2)
        axes[0].set_xticks(range(len(methods)));axes[0].set_xticklabels(['LP','Greedy','Event\nmax','Event\nsubset','Equal','Uniform\nactions'],fontsize=7)
        axes[0].set_ylabel('Minimum visitation ratio');axes[0].set_title('PCE cover, H = 10')
        for method in methods:
            points=[get('pce',10,n,method) for n in [1024,4096,16384]]
            axes[1].errorbar([p['budget']/1000 for p in points],[p['gap']['mean'] for p in points],
                yerr=[p['gap']['se'] for p in points],color=COLORS[method],marker='o',markersize=3,
                capsize=2,linewidth=1.2,label=NAMES[method])
        axes[1].set_xlabel('Total episodes (thousands)');axes[1].set_ylabel('True Nash gap')
        axes[1].set_title('Real-successor fitting');axes[1].legend(frameon=False,fontsize=6.5)
        for ax in axes:ax.grid(alpha=.15,axis='y');ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.set_ylim(bottom=0)
        fig.tight_layout(pad=.6);fig.savefig(FIG/'structure_pce_budget.pdf',bbox_inches='tight',metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None});fig.savefig(FIG/'structure_pce_budget.png',dpi=180,bbox_inches='tight');plt.close(fig)
    for kind in ['public','unknown']:
        methods=sorted({r['method'] for r in raw[kind]})
        lines=[r'\begin{tabular}{rrllrr}',r'\toprule',r'$M$ & Episodes & Method & Nash gap & Coverage & Seconds \\',r'\midrule']
        for m in [8,32,128]:
            for b in [8192,32768,131072]:
                for method in methods:
                    g=get(kind,m,b,method)
                    lines.append(f"{m} & {b:,} & {NAMES[method]} & {cell(g['gap'])} & {g['coverage']['mean']:.4f} & {g['seconds']['mean']:.3f} "+r'\\')
        # Long tables are split by library size to keep page breaks explicit.
        for m in [8,32,128]:
            sub=lines[:4]+[line for line in lines[4:] if line.startswith(f'{m} &')]+[r'\bottomrule',r'\end{tabular}']
            (FIG/f'structure_{kind}_M{m}.tex').write_text('\n'.join(sub)+'\n')
        longtable(kind,lines[2],lines[4:],'rrllrr',
                  ('Public' if kind=='public' else 'Unknown')+' entrance: 16 seeds; complete episode budgets; gap means $\\pm$ standard errors. Coverage is the minimum visitation ratio; seconds include output matrix computation.',
                  'tab:structure-'+kind)
    if 'pce' in raw:
        all_rows=[]
        for h in [6,10]:
            lines=[r'\begin{tabular}{rllrrr}',r'\toprule',r'$n$ & Method & Nash gap & Coverage & Episodes & Seconds \\',r'\midrule']
            for n in [1024,4096,16384]:
                for method in ['lp','greedy','event_max','event_subset','equal','uniform_actions']:
                    g=get('pce',h,n,method)
                    lines.append(f"{n:,} & {NAMES[method]} & {cell(g['gap'])} & {g['coverage']['mean']:.4f} & {g['episodes']:,.1f} & {g['seconds']['mean']:.2f} "+r'\\')
                    all_rows.append(str(h)+' & '+lines[-1])
            lines += [r'\bottomrule',r'\end{tabular}'];(FIG/f'structure_pce_H{h}.tex').write_text('\n'.join(lines)+'\n')
        longtable('pce',r'$H$ & $n$ & Method & Nash gap & Coverage & Episodes & Seconds \\',all_rows,'rrllrrr',
                  'Coupled PCE games: eight seeds; shared calibration; all collection, fitting, and output matrix costs. Gaps are means $\\pm$ standard errors.',
                  'tab:structure-pce')
    (OUTPUT/'paper_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    paths=[p for kind in raw for p in (DATA/SOURCES[kind]).glob('*') if p.is_file()]
    hashes={p.relative_to(DATA).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    (OUTPUT/'paper_input_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps(dict(status=summary['status'],rows={k:len(v) for k,v in raw.items()},groups=len(summary['groups']))))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--allow-partial',action='store_true')
    main(parser.parse_args().allow_partial)

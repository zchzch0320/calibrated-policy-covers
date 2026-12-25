"""Generate paper plots and numeric tables directly from the preserved raw CSVs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
data=root/'results/recurrent_reward'
output=root/'derived/recurrent_reward';output.mkdir(parents=True,exist_ok=True)
files=[data/'all_results.csv']
df=pd.read_csv(files[0])
assert len(df)==432 and not df.duplicated(['H','p','seed','cover','method','allocation_n']).any()
assert (df.loc[df.cover!='privileged','total_episodes']==df.loc[df.cover!='privileged','budget_target']).all()
assert (df.loc[df.cover!='pce','overhead_episodes']==0).all()
assert np.isfinite(df.true_gap).all() and (df.true_gap>=-1e-10).all()
for _,group in df[df.cover!='privileged'].groupby(['H','seed','allocation_n']):
    assert group.total_episodes.nunique()==1 and len(group)==4
df.to_csv(output/'all_results.csv',index=False)
summary=df.groupby(['H','allocation_n','cover','method']).agg(
    gap=('true_gap','mean'),se=('true_gap','sem'),total_episodes=('total_episodes','mean'),
    post_episodes=('post_episodes','mean'),seconds=('total_seconds','mean')).reset_index()
summary.to_csv(output/'summary.csv',index=False)
out=root/'derived/figures';out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(8,2.65))
for ax,H in zip(axes,[3,5]):
    for cover,color in [('pce','#bc4749'),('uniform','#386cb0')]:
        for method,marker,ls in [('model','o','-'),('real','s','--')]:
            part=summary[(summary.H==H)&(summary.cover==cover)&(summary.method==method)]
            ax.errorbar(part.total_episodes.to_numpy(),part.gap.to_numpy(),yerr=1.96*part.se.to_numpy(),color=color,marker=marker,ls=ls,
                        capsize=2,label=f'{"PCE" if cover=="pce" else "Uniform"} + {"model PE" if method=="model" else "real fitted"}')
    ax.set(title=f'({"a" if H==3 else "b"}) Coupled game, H = {H}',xlabel='total environment episodes',ylabel='exact Nash gap')
    ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0)); ax.grid(alpha=.2)
axes[0].legend(fontsize=7,frameon=False)
fig.tight_layout(pad=.5)
fig.savefig(out/'coupled_total_budget.pdf',bbox_inches='tight',metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None})
fig.savefig(out/'coupled_total_budget.png',dpi=200,bbox_inches='tight')
plt.close(fig)
rows=[]
for H in [3,5]:
    part=summary[(summary.H==H)&(summary.allocation_n==1024)]
    for _,r in part.iterrows():
        rows.append(f"{H} & {r['cover'].capitalize()} & {r['method']} & {r.gap:.4f} $\\pm$ {r.se:.4f} & {r.total_episodes:,.0f} & {r.seconds:.2f} \\\\")
(out/'coupled_table_rows.tex').write_text('\n'.join(rows)+'\n')
manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(output/'sha256.json').write_text(json.dumps(manifest,indent=2))
print(summary.to_string(index=False))
print('Paired PCE model minus real differences at largest allocation:')
for H in [3,5]:
    x=df[(df.H==H)&(df.cover=='pce')&(df.allocation_n==1024)].pivot(index='seed',columns='method',values='true_gap')
    d=x.model-x.real;se=d.std(ddof=1)/np.sqrt(len(d))
    print(H,d.mean(),(d.mean()-1.96*se,d.mean()+1.96*se))

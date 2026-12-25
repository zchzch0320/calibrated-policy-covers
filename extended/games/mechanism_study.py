"""Conditional mechanism diagnostics; privileged quantities are evaluator-only.

The shared-task study supplies the covers. Calibration and fitting use fresh
observations. Only the evaluator can compute the population weights.
"""
import argparse, csv, hashlib, json, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from acmg_experiments.shared_tasks import make_case, PublicTask, RadixDecoder
from acmg_experiments.calibration_study import (CompactSelector, collect_calibration,
    frequency_table, collect_histograms, fit_histograms, evaluate_responses)
from acmg_experiments.pce import ObservationPolicy, uniform_policy_covers
from acmg_experiments.mixture import solve_frequency_mixture
from acmg_experiments.mixture_baselines import frequency_weights, empirical_objective
from acmg_experiments.algorithms import target_reachability_policy
from acmg_experiments.core import best_response_max, best_response_min, state_action_occupancy

CAL_COUNTS = [64, 256, 1024]
FIT_COUNTS = [8192, 65536]
FOLLOWUP_SCENARIOS = ['lock_H10_S2_l0', 'branch_H6_S4_l0.2', 'branch_H10_S4_l0.02']


def save(path, obj):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    if not rows: return
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def restore_covers(records):
    return [[ObservationPolicy(p['H'], p['J'], [None if s is None else CompactSelector(
        [RadixDecoder(**d) for d in s['decoders']], np.asarray(s['heads']))
        for s in p['selectors']], p['name']) for p in stage] for stage in records]


def exact_population(env, covers, decoders):
    """Evaluator-only matrix propagation, integrating common emissions exactly."""
    matrices, tables, reaches = [], [], []
    transition_cache = {}
    for target, stage in enumerate(covers):
        columns = []
        for policy in stage:
            law = env._latent_game.d0.copy()
            for h in range(target):
                selector = policy.selectors[h]
                if selector is None:
                    key = (h, None)
                else:
                    key = (h, tuple(d.coordinate for d in selector.decoders), selector.heads.tobytes())
                if key not in transition_cache:
                    joint = np.zeros((env.S, env.J))
                    for z in range(env.S):
                        for k in range(env.nuisance_size):
                            joint[z] += policy.action_probabilities(h, env.observation_id(h,z,k))/env.nuisance_size
                    transition_cache[key] = np.einsum('sj,sjz->sz', joint,
                        env._latent_game.P[h].reshape(env.S,env.J,env.S))
                law = law @ transition_cache[key]
            columns.append(law)
        d = np.asarray(columns).T; matrices.append(d)
        reaches.append(np.array([target_reachability_policy(env._latent_game,target,z)[1] for z in range(env.S)]))
        blocks = []
        for decoder in decoders:
            emission = np.zeros((env.S,env.S))
            for z in range(env.S):
                for k in range(env.nuisance_size):
                    emission[decoder(env.observation_id(target,z,k)),z] += 1/env.nuisance_size
            blocks.append(emission @ d)
        tables.append(None if target in (0,env.H-1) else np.concatenate(blocks))
    return matrices, tables, reaches


def stable_weights(d, lp, beta=.005, relative_loss=.01):
    """Largest blend with equal weights retaining 99% of the optimal score."""
    equal = np.ones(len(lp))/len(lp)
    target = (1-relative_loss)*empirical_objective(d,lp,beta)
    a, b, c = d@lp, d@equal, d.max(axis=1)
    decreasing = a > b+1e-14
    gamma = min(1., float(np.min((a[decreasing]+2*beta-target*c[decreasing])/
                                 (a[decreasing]-b[decreasing])))) if decreasing.any() else 1.
    gamma = max(0., gamma)
    w = (1-gamma)*lp + gamma*equal
    assert empirical_objective(d,w,beta) >= target-1e-8
    return w, gamma


def population_lp(d):
    """Zero-slack diagnostic LP with a floating-point feasibility tolerance.

    The original learner's checker uses min(1e-7,beta), which is exactly
    zero at beta=0. Keep that frozen learner unchanged; check the diagnostic
    solve independently instead of adding artificial probability slack.
    """
    m=d.shape[1]
    result=linprog(np.r_[np.zeros(m),-1.],A_ub=np.c_[-d,d.max(axis=1)],
        b_ub=np.zeros(d.shape[0]),A_eq=np.r_[np.ones(m),0.][None,:],b_eq=[1.],
        bounds=[(0.,1.)]*(m+1),method='highs')
    if not result.success: raise RuntimeError(result.message)
    w=np.maximum(result.x[:-1],0.);w/=w.sum()
    assert empirical_objective(d,w,0.)>=result.x[-1]-1e-8
    return w


def choose(tables, covers, method):
    weights=[]; blends=[]
    for d,cover in zip(tables,covers):
        if d is None or method=='equal': w=np.ones(len(cover))/len(cover); blend=1.
        elif method=='stable':
            w,blend=stable_weights(d,solve_frequency_mixture(d,.005)[0])
        elif method=='oracle': w=population_lp(d); blend=0.
        else:
            w=frequency_weights(d,'greedy' if method.startswith('greedy') else method,
                iterations=4096 if method=='greedy4096' else 256); blend=0.
        weights.append(w); blends.append(blend)
    return weights, blends


def alignment_metrics(view, fitted, mixtures):
    """Pathwise chi-square transfer for the actual, data-dependent responses."""
    game=view.evaluate_augmented_game(); pi=np.zeros((view.H,game.S,view.A)); nu=np.zeros((view.H,game.S,view.B))
    q=np.zeros_like(game.R); v=np.zeros((view.H+1,game.S))
    for h in range(view.H):
        for z in range(view.S):
            for k in range(view.nuisance_size):
                s=z*view.nuisance_size+k; x=view.observation_id(h,z,k)
                pi[h,s],nu[h,s],v[h,s]=fitted[h].solve(x); q[h,s]=fitted[h].q(x)
    bp,_=best_response_max(game,nu); bn,_=best_response_min(game,pi)
    _,plus=state_action_occupancy(game,bp,nu); _,minus=state_action_occupancy(game,pi,bn)
    target=game.R.copy()
    for h in range(view.H-1): target[h]+=np.einsum('sabx,x->sab',game.P[h],v[h+1])
    e=np.abs(q-target); result=[]
    for h in range(view.H-1):
        rho=np.broadcast_to(np.repeat(np.asarray(mixtures[h])/view.nuisance_size,
             view.nuisance_size)[:,None,None]/view.J, e[h].shape)
        mse=float(np.sum(rho*e[h]**2)); record=dict(stage=h,mse=mse)
        for name,mu in [('plus',plus[h]),('minus',minus[h])]:
            unsupported=bool(np.any((rho==0)&(mu>1e-12)))
            kappa=None if unsupported else float(np.sum(np.divide(mu**2,rho,out=np.zeros_like(mu),where=rho>0)))
            residual=float(np.sum(mu*e[h]))
            bound=None if unsupported else float(np.sqrt(max(0.,kappa*mse)))
            if bound is not None: assert residual<=bound+1e-8
            record[name]=dict(kappa_chi=kappa,residual=residual,chi_bound=bound,
                 state_residual=np.sum(mu*e[h],axis=(1,2)).reshape(view.S,view.nuisance_size).sum(axis=1).tolist())
        result.append(record)
    return result


def audit_case(source, output):
    begin=perf_counter(); source=Path(source); output=Path(output)/source.name; output.mkdir(exist_ok=True)
    record=json.loads((source/'provider.json').read_text()); env,ds=make_case(*record['scenario'],record['seed'])
    covers=restore_covers(record['covers']); matrices,pop,reaches=exact_population(env,covers,ds)
    with np.load(source/'calibration.npz') as raw: empirical,_=frequency_table(raw,covers,ds,64,env.S)
    rows=[]; summaries=[]
    for method in ['lp','greedy','equal','uniform_actions']:
        old=json.loads((source/(method+'_fits.json')).read_text()); weights=[np.asarray(w) for w in old['weights']]
        if method=='uniform_actions':
            uc=uniform_policy_covers(env); mats,_,_=exact_population(env,uc,ds)
        else: mats=matrices
        for h in range(1,env.H-1):
            d=empirical[h]; p=pop[h]; w=weights[h]; q=mats[h]@w
            if method=='uniform_actions': empirical_t=None; true_t=None; delta=None
            else:
                empirical_t=empirical_objective(d,w,.005); true_t=empirical_objective(p,w,0.)
                delta=float(np.max(np.abs(d-p)))
            oracle=population_lp(p)
            rows.append(dict(case=source.name,scenario=source.name.split('_seed')[0],seed=record['seed'],
                method=method,stage=h,members=len(w),empirical_t=empirical_t,population_t=true_t,
                oracle_t=empirical_objective(p,oracle,0.),frequency_max_error=delta,
                effective_support=float(1/np.sum(w*w)),support=int(np.sum(w>1e-9)),
                coverage=float(np.min(q/reaches[h])),min_occupancy=float(q.min()),
                occupancy_equal_l1=float(np.abs(q-matrices[h].mean(axis=1)).sum()),
                cover_deficit=float(np.max(reaches[h]-matrices[h].max(axis=1)))))
        for key,fit in old['fits'].items():
            summaries.append(dict(case=source.name,method=method,fit=key,**{
                k:v for k,v in fit['metrics'].items() if not isinstance(v,list)}))
    write_csv(output/'stages.csv',rows); write_csv(output/'shared_fits.csv',summaries)
    save(output/'population.json',dict(matrices=[d.tolist() for d in matrices],reaches=[d.tolist() for d in reaches]))
    result=dict(case=source.name,seconds=perf_counter()-begin,stages=len(rows));save(output/'complete.json',result);return result


def followup_case(source, output, smoke=False):
    begin=perf_counter(); source=Path(source); output=Path(output)/source.name; output.mkdir(exist_ok=True)
    record=json.loads((source/'provider.json').read_text()); env,ds=make_case(*record['scenario'],record['seed'])
    covers=restore_covers(record['covers']); matrices,pop,reaches=exact_population(env,covers,ds)
    ns=[16,32] if smoke else CAL_COUNTS; fs=[256,1024] if smoke else FIT_COUNTS; tasks=2 if smoke else 8
    raw,cal_times=collect_calibration(env,covers,ns,record['seed']+20261107)
    np.savez_compressed(output/'calibration.npz',**raw)
    tables={n:frequency_table(raw,covers,ds,n,env.S)[0] for n in ns}
    variants=[(n,m) for n in ns for m in ['lp','greedy','stable']]+[(ns[0],'greedy4096'),(0,'equal'),(0,'uniform_actions'),(0,'oracle')]
    rows=[]; diagnostics=[]; pc=int(record['pce']['pce_episodes']); members=sum(map(len,covers[1:-1]))
    for n,method in variants:
        tag=f'{method}_cal{n}'; chosen_covers=covers
        if method=='uniform_actions':
            chosen_covers=uniform_policy_covers(env); w=[np.ones(1)]*env.H; blends=[1.]*env.H
            mats,_,_=exact_population(env,chosen_covers,ds)
        else:
            w,blends=choose(pop if n==0 else tables[n],covers,method); mats=matrices
        mixtures=[d@weight for d,weight in zip(mats,w)]
        coverage=min(float(np.min(q/r)) for q,r in zip(mixtures[:-1],reaches[:-1]))
        buffers,times=collect_histograms(env,chosen_covers,w,fs,record['seed']+48000000)
        np.savez_compressed(output/(tag+'_histograms.npz'),**{f'n{k}':v for k,v in buffers.items()})
        stage_records=[]
        for h in range(1,env.H-1):
            stage_records.append(dict(stage=h,population_t=None if method=='uniform_actions' else empirical_objective(pop[h],w[h],0.),
                empirical_t=None if n==0 else empirical_objective(tables[n][h],w[h],.005),
                effective_support=float(1/np.sum(w[h]**2)),equal_blend=blends[h]))
        details=dict(weights=[x.tolist() for x in w],stages=stage_records,fits={})
        for fit_n in fs:
            for task in range(tasks):
                view=PublicTask(env,task); fitted,fit_seconds=fit_histograms(view,ds,buffers[fit_n])
                metrics=evaluate_responses(view,fitted,mixtures); alignment=alignment_metrics(view,fitted,mixtures)
                details['fits'][f'n{fit_n}_task{task}']=dict(metrics=metrics,alignment=alignment,
                    heads=[dict(coordinate=f.decoder.coordinate,heads=f.heads.tolist()) for f in fitted])
                chi=sum(s[sign]['chi_bound'] for s in alignment for sign in ['plus','minus']) if all(
                    s[sign]['chi_bound'] is not None for s in alignment for sign in ['plus','minus']) else None
                rows.append(dict(case=source.name,scenario=source.name.split('_seed')[0],seed=record['seed'],
                    method=method,calibration_per_member=n,fit_per_stage=fit_n,task=task,
                    provider_episodes=0 if method=='uniform_actions' else pc,calibration_episodes=n*members,
                    fitting_episodes=(env.H-1)*fit_n,privileged=int(method=='oracle'),coverage=coverage,
                    chi_bound_sum=chi,fit_seconds=fit_seconds,**{k:v for k,v in metrics.items() if not isinstance(v,list)}))
        save(output/(tag+'_fits.json'),details)
        diagnostics.append(dict(variant=tag,elapsed=perf_counter()-begin))
        save(output/'progress.json',dict(case=source.name,completed=diagnostics))
        print(json.dumps(dict(case=source.name,variant=tag,elapsed=perf_counter()-begin)),flush=True)
    write_csv(output/'results.csv',rows)
    result=dict(case=source.name,seconds=perf_counter()-begin,rows=len(rows),new_simulator_episodes=env.training_episodes)
    save(output/'complete.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['audit','followup','smoke'],required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seed-limit',type=int,default=32);p.add_argument('--case',default='')
    args=p.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    cases=sorted(Path(args.source).glob('*_seed*'))
    cases=[c for c in cases if int(c.name.split('_seed')[1])<1000+args.seed_limit and (not args.case or c.name==args.case)]
    if args.mode!='audit': cases=[c for c in cases if c.name.split('_seed')[0] in FOLLOWUP_SCENARIOS]
    sources=[Path(__file__)]+sorted((Path(__file__).parent/'acmg_experiments').glob('*.py'))
    protocol=dict(version='mechanism-20261107-v2',source_hash=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sources)).hexdigest(),
        mode=args.mode,cases=[c.name for c in cases],calibration=CAL_COUNTS,fit=FIT_COUNTS,tasks=8,
        source_protocol=json.loads((Path(args.source)/'protocol.json').read_text()),
        design='Conditional follow-up on saved 32 providers; new shared calibration prefixes and fresh stage fitting buffers; equal fitting counts, costs reported, NOT matched total budget.',
        variants='LP, greedy256, LP 99%-score equal-blend at n=64,256,1024; greedy4096 at n=64; equal; uniform actions; privileged population LP beta=0.',
        scope='Diagnostic settings selected to represent three existing outcomes. No claim of independent environmental replication or universal LP superiority.',
        inference='Paired seed-level worst-of-eight-task gap; calibration, objective, sparsity, chi-square/BR residual mediation; report all variants. No tuning or stopping on significance.',
        primary_contrasts='At fit65536: LP1024-LP64; LPstable64-LP64; greedy4096-LP64; LP64-uniform. All three settings, Holm across these 12 paired contrasts.',
        failures='Record whole-case failures, no silent fallbacks; resume only completed cases under identical protocol.')
    pp=root/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol: raise RuntimeError('protocol mismatch')
    save(pp,protocol);failures=[];timings=[];start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending={}
        for c in cases:
            if (root/c.name/'complete.json').exists(): continue
            future=pool.submit(audit_case,str(c),str(root)) if args.mode=='audit' else pool.submit(followup_case,str(c),str(root),args.mode=='smoke')
            pending[future]=c.name
        for future in as_completed(pending):
            try: r=future.result();timings.append(r);print(json.dumps(r),flush=True)
            except Exception:
                failure=dict(case=pending[future],traceback=traceback.format_exc());failures.append(failure)
                save(root/(pending[future]+'_failure.json'),failure);print(json.dumps(failure),flush=True)
    for filename in (['stages.csv','shared_fits.csv'] if args.mode=='audit' else ['results.csv']):
        rows=[]
        for c in cases:
            path=root/c.name/filename
            if path.exists():
                with path.open() as f: rows.extend(csv.DictReader(f))
        write_csv(root/('all_'+filename),rows)
    save(root/'completion.json',dict(expected=len(cases),completed=sum((root/c.name/'complete.json').exists() for c in cases),
        failures=failures,wall_seconds=perf_counter()-start,workers=args.workers,timings=timings))
    if failures: raise SystemExit(1)


if __name__=='__main__':main()

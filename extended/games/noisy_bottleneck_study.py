"""Noisy parallel bottlenecks: observable learning with complete-budget controls."""
import argparse,csv,hashlib,json,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from time import perf_counter
import numpy as np
from acmg_experiments.core import TabularZeroSumMG,backward_nash
from acmg_experiments.shared_tasks import RadixGame,RadixDecoder,compact_covers
from acmg_experiments.pce import run_pce,uniform_policy_covers
from acmg_experiments.calibration_study import (collect_calibration,frequency_table,
    collect_histograms,fit_histograms,evaluate_responses,fitted_state)
from acmg_experiments.mixture_baselines import frequency_weights,empirical_objective
from mechanism_study import exact_population,alignment_metrics,restore_covers

SCENARIOS=[(6,2),(10,2),(6,4),(10,4)]
VARIANTS=[('lp',256),('greedy',256),('greedy4096',256),
          ('lp',64),('greedy',64),('greedy4096',64),('equal',0),('uniform_actions',0)]
MULTIPLIERS=[1.25,2.,5.]


def save(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)


def source_hash():
    root=Path(__file__).resolve().parent
    paths=[Path(__file__),root/'mechanism_study.py']+sorted((root/'acmg_experiments').glob('*.py'))
    return hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in paths)).hexdigest()


class BottleneckGame(RadixGame):
    def rollout(self,*args,**kwargs):
        result=super().rollout(*args,**kwargs)
        if getattr(self,'progress_path',None) and self.training_episodes%20000==0:
            save(self.progress_path,dict(phase='provider',episodes=self.training_episodes,
                elapsed=perf_counter()-self.provider_start))
        return result


def make_bottleneck(horizon,actions,seed):
    if horizon<3 or actions not in (2,4):raise ValueError('unsupported dimensions')
    S=4;lo=1/(5*horizon);hi=1-lo;alpha=1/horizon
    rng=np.random.default_rng(seed+19000000)
    p=np.zeros((horizon-1,S,actions,actions,S))
    gate=np.full((actions,actions),lo);gate[:2,:]=hi
    gate[:2,:2]=np.array([[hi,hi-alpha],[lo,hi]])
    for h in range(horizon-2):
        p[h,0,:,:,0]=1.
        for z in range(1,S):
            g=gate[rng.permutation(actions)][:,rng.permutation(actions)]
            p[h,z,:,:,z]=g;p[h,z,:,:,0]=1-g
    for z in range(S):
        # Interior matching game with unknown row/column perturbations.
        g=(actions*np.eye(actions)-1)/(actions-1)
        g+=rng.uniform(-.1,.1,(actions,1))+rng.uniform(-.1,.1,(1,actions))
        g/=np.max(np.abs(g))
        g=g[rng.permutation(actions)][:,rng.permutation(actions)]
        sign=np.array([1.,1.,-1.,-1.])[rng.permutation(S)]
        base=np.full(S,.15);base[z]=.55
        p[-1,z]=base[None,None,:]+.08*g[:,:,None]*sign[None,None,:]
    reward=np.zeros((horizon,S,actions,actions));reward[-1,1]=1.
    latent=TabularZeroSumMG(p,reward,np.ones(S)/S,'noisy_parallel_bottleneck')
    env=BottleneckGame(latent,2,seed%2)
    decoders=[RadixDecoder(i,2,horizon,S,str(i)) for i in range(2)]
    np.random.default_rng(seed+19100000).shuffle(decoders)
    return env,decoders


class TerminalTask:
    """Four publicly specified one-hot terminal rewards, same for all methods."""
    def __init__(self,env,task):
        self.base=env;self.task=int(task)
        for name in ['H','S','A','B','J','p','width','nuisance_size']:setattr(self,name,getattr(env,name))
    def reward_matrix(self,h,x):
        return np.full((self.A,self.B),float(h==self.H-1 and int(x)%self.S==self.task))
    def observation_id(self,*args):return self.base.observation_id(*args)
    def evaluate_augmented_game(self):
        g=self.base.evaluate_augmented_game();r=np.zeros_like(g.R)
        r[-1,self.task*self.nuisance_size:(self.task+1)*self.nuisance_size]=1.
        return TabularZeroSumMG(g.P,r,g.d0,'terminal_task_'+str(self.task))


def structural_diagnostics(env):
    """Evaluator-only checks of bottleneck, variance, and equilibrium relevance."""
    H,A=env.H,env.A;lo=1/(5*H);hi=1-lo;alpha=1/H
    retain=((2*A-1)*hi+(A-1)**2*lo-alpha)/A**2
    gate_value=(hi*(hi-lo)+alpha*lo)/(hi-lo+alpha)
    law=env._latent_game.d0.copy();rows=[]
    for h in range(H-1):
        expected=np.r_[1-.75*retain**h,np.full(3,.25*retain**h)]
        assert np.allclose(law,expected,atol=1e-12)
        rows.append(dict(stage=h,uniform_law=law.tolist(),uniform_to_max_lane=(retain/hi)**h,
            lane_max_reach=.25*hi**h,lane_equilibrium_reach_for_own_task=.25*gate_value**h))
        if h<H-2:law=np.einsum('s,sabz->z',law,env._latent_game.P[h])/env.J
    probabilities=env._latent_game.P[-1]
    assert probabilities.min()>=.07-1e-12 and probabilities.max()<=.63+1e-12
    variance=probabilities*(1-probabilities)
    # Each lane's own public task has an exact gate equilibrium retaining v.
    reaches=[]
    from acmg_experiments.core import state_action_occupancy
    for task in range(1,4):
        reward=np.zeros_like(env._latent_game.R);reward[-1,task]=1
        game=TabularZeroSumMG(env._latent_game.P,reward,env._latent_game.d0,'check')
        pi,nu,_,_,_=backward_nash(game);d,_=state_action_occupancy(game,pi,nu)
        assert np.allclose(d[:-1,task],.25*gate_value**np.arange(H-1),atol=1e-9)
        reaches.append(float(d[-2,task]))
    return dict(uniform_retention=retain,gate_value=gate_value,stages=rows,
        min_terminal_label_variance=float(variance.min()),
        terminal_variance_by_state=np.min(variance,axis=(1,2,3)).tolist(),
        critical_equilibrium_mass=reaches,
        terminal_probability_range=[float(probabilities.min()),float(probabilities.max())])


def select_weights(covers,tables,method):
    start=perf_counter();weights=[];records=[];failures=[]
    for h,(cover,d) in enumerate(zip(covers,tables)):
        if d is None or method=='equal':w=np.ones(len(cover))/len(cover)
        else:
            try:w=frequency_weights(d,'greedy' if method.startswith('greedy') else method,
                                    iterations=4096 if method=='greedy4096' else 256)
            except Exception as exc:
                w=np.ones(len(cover))/len(cover);failures.append(dict(stage=h,error=repr(exc)))
            records.append(dict(stage=h,empirical_t=empirical_objective(d,w,.005),
                passes_check=empirical_objective(d,w,.005)>=7/(10*min(4,len(cover)))-1e-9))
        weights.append(w)
    return weights,dict(optimization_seconds=perf_counter()-start,stages=records,failures=failures)


def run_case(config):
    H,A,seed,root,smoke=config;key=f'noisy_H{H}_A{A}_seed{seed}'
    out=Path(root)/key;out.mkdir(exist_ok=True);final=out/'case.json';begin=perf_counter()
    if final.exists():
        result=json.loads(final.read_text());assert result['source_hash']==source_hash();return result
    env,ds=make_bottleneck(H,A,seed)
    save(out/'structure.json',structural_diagnostics(env))
    if (out/'provider.json').exists():
        saved=json.loads((out/'provider.json').read_text());assert saved['source_hash']==source_hash()
        covers=restore_covers(saved['covers']);pce=saved['pce']
    else:
        env.progress_path=out/'provider_progress.json';env.provider_start=perf_counter()
        covers,pce=run_pce(env,ds,np.random.default_rng(seed+19200000),
            4 if smoke else 64,3 if smoke else 24,3 if smoke else 24,.15,.4,
            rounds=1 if smoke else None)
        env.progress_path=None
        pce['empty_stages']=[h for h,c in enumerate(covers) if not c]
        fallback=uniform_policy_covers(env)
        covers=[c if c else fallback[h] for h,c in enumerate(covers)]
        encoded,covers=compact_covers(covers)
        save(out/'provider.json',dict(source_hash=source_hash(),H=H,A=A,seed=seed,pce=pce,covers=encoded))
    print(json.dumps(dict(case=key,event='provider_done',episodes=pce['pce_episodes'],
                          seconds=pce['pce_seconds'])),flush=True)
    cal_counts=[8,16] if smoke else [64,256]
    raw,cal_times=collect_calibration(env,covers,cal_counts,seed+19300000)
    np.savez_compressed(out/'calibration.npz',**raw)
    tables={};frequency_seconds={}
    for n in cal_counts:tables[n],frequency_seconds[n]=frequency_table(raw,covers,ds,n,4)
    pc=int(pce['pce_episodes']);members=sum(map(len,covers[1:-1]))
    base=pc+max(cal_counts)*members;caps=[int(np.ceil(base*k)) for k in MULTIPLIERS]
    equal=[np.ones(len(c))/len(c) for c in covers]
    matrices,population,maximum=exact_population(env,covers,ds)
    uc=uniform_policy_covers(env);umatrices,_,_=exact_population(env,uc,ds)
    provider_deficit=max(float(np.max(reach-d.max(axis=1))) for reach,d in zip(maximum,matrices))
    variants=VARIANTS if not smoke else [(m,16 if c==256 else 8 if c==64 else 0) for m,c in VARIANTS]
    rows=[]
    for method,ncal in variants:
        tag=f'{method}_cal{ncal}';provider=pc;cc=ncal*members;selected=covers;mats=matrices
        if method=='uniform_actions':
            provider=0;selected=uc;mats=umatrices;w=[np.ones(1)]*H
            info=dict(optimization_seconds=0.,stages=[],failures=[]);overhead=0.
        elif method=='equal':
            w=equal;info=dict(optimization_seconds=0.,stages=[],failures=[]);overhead=pce['pce_seconds']
        else:
            w,info=select_weights(covers,tables[ncal],method)
            overhead=pce['pce_seconds']+cal_times[ncal]+frequency_seconds[ncal]+info['optimization_seconds']
        counts=[(cap-provider-cc)//(H-1) for cap in caps]
        if min(counts)<=0:raise RuntimeError('no fitting budget')
        hist,times=collect_histograms(env,selected,w,counts,seed+19400000)
        np.savez_compressed(out/(tag+'_histograms.npz'),**{f'n{n}':v for n,v in hist.items()})
        mixtures=[d@weight for d,weight in zip(mats,w)]
        coverage=min(float(np.min(q/reach)) for q,reach in zip(mixtures[:-1],maximum[:-1]))
        detail=dict(weights=[weight.tolist() for weight in w],optimizer=info,fits={})
        for nfit,cap,multiplier in zip(counts,caps,MULTIPLIERS):
            fits=[];total_fit_seconds=0.
            for task in range(4):
                view=TerminalTask(env,task);fitted,seconds=fit_histograms(view,ds,hist[nfit])
                metrics=evaluate_responses(view,fitted,mixtures)
                alignment=alignment_metrics(view,fitted,mixtures)
                detail['fits'][f'n{nfit}_task{task}']=dict(heads=fitted_state(fitted),metrics=metrics,alignment=alignment)
                fits.append((task,metrics,seconds));total_fit_seconds+=seconds
            for task,metrics,seconds in fits:
                used=provider+cc+(H-1)*nfit;assert 0<=cap-used<H-1
                rows.append(dict(scenario=f'noisy_H{H}_A{A}',seed=seed,method=method,
                    calibration_per_member=ncal,task=task,budget_multiplier=multiplier,budget=cap,
                    provider_episodes=provider,calibration_episodes=cc,fitting_episodes=(H-1)*nfit,
                    total_episodes=used,fit_per_stage=nfit,coverage=coverage,provider_deficit=provider_deficit,
                    provider_fallback_stages=len(pce['empty_stages']) if provider else 0,
                    optimizer_failures=len(info['failures']),total_seconds=overhead+times[nfit]+total_fit_seconds,
                    single_task_seconds=overhead+times[nfit]+seconds,
                    **{k:v for k,v in metrics.items() if not isinstance(v,list)}))
        save(out/(tag+'_fits.json'),detail)
        save(out/'progress.json',dict(case=key,completed_variant=tag,elapsed=perf_counter()-begin,rows=rows))
        print(json.dumps(dict(case=key,event='variant_done',variant=tag,elapsed=perf_counter()-begin)),flush=True)
    with (out/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(case=key,source_hash=source_hash(),case_seconds=perf_counter()-begin,
        provider_episodes=pc,provider_seconds=pce['pce_seconds'],rows=len(rows),caps=caps,
        provider_deficit=provider_deficit,physical_new_episodes=env.training_episodes)
    save(final,result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--mode',choices=['smoke','formal'],default='formal')
    parser.add_argument('--workers',type=int,default=8);parser.add_argument('--seeds',type=int,default=32)
    parser.add_argument('--seed-start',type=int,default=20000)
    args=parser.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    smoke=args.mode=='smoke';scenarios=[(3,2),(3,4)] if smoke else SCENARIOS
    seeds=list(range(args.seed_start,args.seed_start+args.seeds))
    protocol=dict(version='noisy-bottleneck-20261107-v1',source_hash=source_hash(),mode=args.mode,
        scenarios=scenarios,seeds=seeds,
        variants=VARIANTS if not smoke else [(m,16 if c==256 else 8 if c==64 else 0) for m,c in VARIANTS],
        budget_multipliers=MULTIPLIERS,tasks=[0,1,2,3],
        primary='LP cal256 versus greedy256 cal256 and uniform actions at budget multiplier5; four settings; eight paired contrasts, Holm family.',
        secondary='All variants and all caps retained; cal64 and greedy4096 are sensitivity controls, never selected by test gap.',
        budget='Within each provider seed all methods share ceil(multiplier*(PCE+256*member_sum)); own costs deducted; uniform spends entire cap fitting; all tasks reuse data equally.',
        environment=dict(states=4,hidden_coordinates=2,gate_high='1-1/(5H)',gate_low='1/(5H)',gate_alpha='1/H',
            terminal_base_diagonal=.55,terminal_base_off_diagonal=.15,terminal_amplitude=.08),
        provider=dict(regression=4 if smoke else 64,centers=3 if smoke else 24,
            tests=3 if smoke else 24,rounds=1 if smoke else 'S*H',gamma=.15,gamma_prime=.4),
        diagnostics='True occupancies, target reachability, Bellman residuals, and terminal variance are evaluator-only; no oracle cover enters learning.',
        failures='Record and retain empty-cover and optimizer equal fallbacks; whole-case failures explicitly reported; no stopping on significance.',
        replication='New environment/provider/calibration/fitting seeds, distinct from previous studies; no performance-driven parameter selection.',
        caveat='Practical PCE counts do not certify sufficient theoretical schedules; conditional cover failures are measured, not discarded.')
    pp=root/'protocol.json';normalized=json.loads(json.dumps(protocol))
    if pp.exists() and json.loads(pp.read_text())!=normalized:raise RuntimeError('protocol mismatch')
    save(pp,protocol);start=perf_counter();failures=[];completed=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,(H,A,seed,str(root),smoke)):(H,A,seed)
                 for seed in seeds for H,A in scenarios}
        for future in as_completed(futures):
            try:r=future.result();completed.append(r);print(json.dumps(r),flush=True)
            except Exception:
                error=dict(config=futures[future],traceback=traceback.format_exc());failures.append(error)
                save(root/f'failure_{len(failures)}.json',error);print(json.dumps(error),flush=True)
    rows=[]
    for path in sorted(root.glob('*/results.csv')):
        with path.open() as f:rows.extend(csv.DictReader(f))
    if rows:
        with (root/'all_results.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(root/'completion.json',dict(expected_cases=len(seeds)*len(scenarios),completed_cases=len(completed),
        rows=len(rows),failures=failures,wall_seconds=perf_counter()-start,workers=args.workers))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()

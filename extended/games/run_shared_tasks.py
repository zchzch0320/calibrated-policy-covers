"""Prespecified, resumable complete-budget/multitask experiment."""
import argparse,csv,hashlib,json,os,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from time import perf_counter
import numpy as np
from acmg_experiments.shared_tasks import make_case,PublicTask,compact_covers,return_weights
from acmg_experiments.calibration_study import (collect_calibration,frequency_table,choose_weights,
    collect_histograms,fit_histograms,evaluate_responses,mixture_diagnostics,fitted_state)
from acmg_experiments.pce import run_pce,uniform_policy_covers
from acmg_experiments.mixture import evaluate_weighted_cover

SCENARIOS=[('lock',6,2,0.),('lock',10,2,0.),('branch',6,4,.02),
           ('branch',6,4,.2),('branch',10,4,.02)]
METHODS=['lp','greedy','l1','return','equal','uniform_actions']


def write_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def source_hash():
    root=Path(__file__).resolve().parent
    paths=[Path(__file__)]+sorted((root/'acmg_experiments').glob('*.py'))
    return hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in paths)).hexdigest()


def run_case(config):
    scenario,seed,root,smoke,tasks,fractions,calibration=config
    family,H,S,leak=scenario; root=Path(root)
    key=f'{family}_H{H}_S{S}_l{leak:g}_seed{seed}'
    out=root/key; out.mkdir(exist_ok=True); final=out/'case.json'
    if final.exists():
        result=json.loads(final.read_text())
        if result['source_hash']!=source_hash(): raise RuntimeError('source changed')
        return dict(case=key,resumed=True,seconds=result['case_seconds'])
    start=perf_counter(); env,ds=make_case(family,H,S,leak,seed)
    covers,pce=run_pce(env,ds,np.random.default_rng(seed+100),
        8 if smoke else 64,4 if smoke else 24,4 if smoke else 24,.15,.4,
        rounds=2 if smoke else None)
    pce['empty_stages']=[h for h,c in enumerate(covers) if not c]
    fallback=uniform_policy_covers(env)
    covers=[c if c else fallback[h] for h,c in enumerate(covers)]
    t=perf_counter(); encoded,compact=compact_covers(covers)
    for h,stage in enumerate(covers):
        for i,policy in enumerate(stage):
            for tstage in range(H):
                for x in range(env.width):
                    obs=tstage*env.width+x
                    assert np.array_equal(policy.action_probabilities(tstage,obs),
                                          compact[h][i].action_probabilities(tstage,obs))
    # Serialization equivalence checks are evaluator overhead, not learner work.
    covers=compact
    write_json(out/'provider.json',dict(source_hash=source_hash(),scenario=scenario,seed=seed,
                                      pce=pce,covers=encoded,validation_seconds=perf_counter()-t))
    print(json.dumps(dict(case=key,event='provider_done',seconds=pce['pce_seconds'],
                          episodes=pce['pce_episodes'])),flush=True)
    raw,cal_seconds=collect_calibration(env,covers,[calibration],seed+20261106)
    np.savez_compressed(out/'calibration.npz',**raw)
    tables,freq_seconds=frequency_table(raw,covers,ds,calibration,states=S)
    pc=int(pce['pce_episodes']); cc=calibration*sum(map(len,covers[1:-1]))
    base=pc+cc
    caps=[int(np.ceil(base*(1+f))) for f in fractions]
    equal=[np.ones(len(c))/len(c) for c in covers]
    # Privileged exact occupancies are evaluator-only and do not select weights.
    pop=evaluate_weighted_cover(env,covers,equal)
    uc=uniform_policy_covers(env); uw=[np.ones(1)]*H
    upop=evaluate_weighted_cover(env,uc,uw)
    rows=[]; details={}
    for method in METHODS:
        if method=='uniform_actions':
            selected,w,provider,calcost,overhead=uc,uw,0,0,0.
            info=dict(status='ok',failures=[],stages=[]); population=upop
        elif method=='equal':
            selected,w,provider,calcost,overhead=covers,equal,pc,0,pce['pce_seconds']
            info=dict(status='ok',failures=[],stages=[]); population=pop
        else:
            if method=='return': w,info=return_weights(env,covers,raw,calibration)
            else: w,info=choose_weights(covers,tables,method,states=S)
            selected,provider,calcost=covers,pc,cc; population=pop
            overhead=pce['pce_seconds']+cal_seconds[calibration]+info['optimization_seconds']
            if method!='return': overhead+=freq_seconds
        counts=[(b-provider-calcost)//(H-1) for b in caps]
        if min(counts)<=0: raise RuntimeError('budget cannot fund fitting')
        buffers,times=collect_histograms(env,selected,w,counts,seed+800000)
        np.savez_compressed(out/(method+'_histograms.npz'),**{f'n{n}':b for n,b in buffers.items()})
        mixtures,coverage=mixture_diagnostics(population,w)
        method_details=dict(weights=[v.tolist() for v in w],optimizer=info,fits={})
        for cap,n,fraction in zip(caps,counts,fractions):
            results=[]; total_fit_time=0.
            for task in range(tasks):
                view=PublicTask(env,task)
                fitted,fit_seconds=fit_histograms(view,ds,buffers[n])
                metrics=evaluate_responses(view,fitted,mixtures)
                total_fit_time+=fit_seconds
                method_details['fits'][f'n{n}_task{task}']=dict(heads=fitted_state(fitted),metrics=metrics)
                results.append((task,metrics,fit_seconds))
            for task,metrics,fit_seconds in results:
                used=provider+calcost+(H-1)*n
                assert 0<=cap-used<H-1
                rows.append(dict(scenario=f'{family}_H{H}_S{S}_l{leak:g}',seed=seed,
                    method=method,task=task,budget_fraction=fraction,budget=cap,
                    provider_episodes=provider,calibration_episodes=calcost,
                    fitting_episodes=(H-1)*n,total_episodes=used,n_fit_per_stage=n,
                    coverage_ratio=coverage,provider_fallback_stages=len(pce['empty_stages']) if provider else 0,
                    optimizer_failures=len(info['failures']),status=info['status'],
                    total_seconds=overhead+times[n]+total_fit_time,
                    single_task_seconds=overhead+times[n]+fit_seconds,
                    **{k:v for k,v in metrics.items() if not isinstance(v,list)}))
        details[method]=method_details
        write_json(out/(method+'_fits.json'),method_details)
        write_json(out/'progress.json',dict(case=key,completed_methods=list(details),rows=rows))
        print(json.dumps(dict(case=key,event='method_done',method=method,elapsed=perf_counter()-start)),flush=True)
    with (out/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    report=dict(case=key,source_hash=source_hash(),scenario=scenario,seed=seed,rows=len(rows),
                case_seconds=perf_counter()-start,provider_seconds=pce['pce_seconds'],
                provider_episodes=pc,calibration_episodes=cc,caps=caps,
                optimizer_failures=sum(len(d['optimizer']['failures']) for d in details.values()))
    write_json(final,report)
    return report


def aggregate(root,expected,failures):
    rows=[]
    for path in sorted(root.glob('*/results.csv')):
        with path.open() as f: rows.extend(csv.DictReader(f))
    if rows:
        with (root/'all_results.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    write_json(root/'completion.json',dict(expected_cases=expected,
        completed_cases=len(list(root.glob('*/case.json'))),rows=len(rows),failures=failures))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seeds',type=int,default=32);p.add_argument('--seed-start',type=int,default=1000)
    p.add_argument('--mode',choices=['smoke','benchmark','formal'],default='formal')
    p.add_argument('--scenario-indices',default='0,1,2,3,4')
    args=p.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    scenarios=[SCENARIOS[int(i)] for i in args.scenario_indices.split(',')]
    smoke=args.mode=='smoke'
    if smoke: scenarios=[('lock',3,2,0.),('branch',3,4,.1)]
    tasks=2 if smoke else 8; fractions=[.25,1.] if smoke else [.25,.5,1.,2.,4.]
    calibration=16 if smoke else 64
    protocol=dict(version='shared-tasks-v2',source_hash=source_hash(),mode=args.mode,
        scenarios=scenarios,seeds=list(range(args.seed_start,args.seed_start+args.seeds)),
        tasks=tasks,budget_fractions=fractions,calibration_per_member=calibration,
        methods=METHODS,l1_alpha=.01,lp_slack=.005,greedy_iterations=256,
        provider=dict(regression=8 if smoke else 64,centers=4 if smoke else 24,tests=4 if smoke else 24,
                      rounds=2 if smoke else 'S*H',gamma=.15,gamma_prime=.4),
        budget='cap=ceil((own PCE reference cost + reference calibration cost)*(1+fraction)); each method pays its own costs',
        task_protocol='All eight public tasks predeclared; one dataset per method reused; return selector uses task0 only',
        main_endpoints='task0 gap, worst-task gap per seed, complete episodes, BR residual, total runtime',
        target_gaps=[.005,.01,.02,.05],
        inference='Paired seed-level differences; tasks/budgets are not independent replicates; no stopping on significance',
        failures='retain provider and optimization fallbacks; entire-case failures recorded, never silently dropped',
        access='No evaluator-only occupancy or best-response data enters training or hyperparameter selection',
        empirical_only='Practical PCE and calibration counts do not certify the theoretical sufficient schedules')
    pp=root/'protocol.json'
    normalized=json.loads(json.dumps(protocol))
    if pp.exists() and json.loads(pp.read_text())!=normalized: raise RuntimeError('protocol mismatch: use new directory')
    write_json(pp,protocol)
    configs=[(s,k,str(root),smoke,tasks,fractions,calibration) for s in scenarios for k in protocol['seeds']]
    failures=[];begin=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,c):c for c in configs}
        for fut in as_completed(futures):
            try: print(json.dumps(fut.result()),flush=True)
            except Exception as e:
                failure=dict(config=futures[fut],error=str(e),traceback=traceback.format_exc())
                failures.append(failure);write_json(root/f'failure_{len(failures)}.json',failure)
                print(json.dumps(failure),flush=True)
    aggregate(root,len(configs),failures)
    write_json(root/'runtime.json',dict(wall_seconds=perf_counter()-begin,workers=args.workers))
    if failures: raise SystemExit(1)


if __name__=='__main__':main()

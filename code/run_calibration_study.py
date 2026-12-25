"""Fixed-budget scan and shared-data public-reward tasks (fixed protocol)."""
import argparse,csv,hashlib,json,traceback
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from acmg_experiments.calibration_study import (StudyGame,TaskView,encode_covers,decode_covers,
    collect_calibration,frequency_table,choose_weights,collect_histograms,fit_histograms,
    evaluate_responses,fitted_state,mixture_diagnostics)
from acmg_experiments.coupled_lock import TerminalCoordinateDecoder,coupled_lock
from acmg_experiments.mixture import evaluate_weighted_cover
from acmg_experiments.pce import run_pce,uniform_policy_covers

METHODS=['lp','greedy','l1','event_max','event_subset']
COUNTS=[16,32,64,128]
TASKS=['success','failure','action_tradeoff']


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def source_hash():
    root=Path(__file__).resolve().parent
    paths=[Path(__file__)]+sorted((root/'acmg_experiments').glob('*.py'))
    return hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in paths)).hexdigest()


def prepare_case(root,H,seed,smoke):
    cache=root/'cache'; cache.mkdir(exist_ok=True)
    key=f'H{H}_seed{seed}'; path=cache/(key+'.json')
    p=4; env=StudyGame(coupled_lock(H,seed),p,seed%p)
    ds=[TerminalCoordinateDecoder(i,p,H,str(i)) for i in range(p)]
    np.random.default_rng(seed+7700).shuffle(ds)
    if path.exists():
        record=json.loads(path.read_text()); covers=decode_covers(record['covers'])
        with np.load(cache/(key+'.npz')) as archive: raw={k:archive[k] for k in archive.files}
        if record['source_hash']!=source_hash(): raise RuntimeError('cached source hash differs')
        return env,ds,covers,raw,record
    covers,pce=run_pce(env,ds,np.random.default_rng(seed+100),
                       8 if smoke else 64,4 if smoke else 24,4 if smoke else 24,
                       .15,.4,rounds=2 if smoke else None)
    # A practical provider can fail to return a stage cover. Retain that
    # failure and use a declared uniform fallback instead of deleting a seed.
    pce['empty_stages']=[h for h,c in enumerate(covers) if not c]
    fallback=uniform_policy_covers(env)
    covers=[c if c else fallback[h] for h,c in enumerate(covers)]
    started=perf_counter(); encoded=encode_covers(covers); compact=decode_covers(encoded)
    pce['pce_seconds']+=perf_counter()-started
    # Verify provider serialization on all observations of this finite benchmark.
    for h,cover in enumerate(covers):
        for i,policy in enumerate(cover):
            for stage in range(H):
                for bits in range(env.width):
                    x=stage*env.width+bits
                    assert np.array_equal(policy.action_probabilities(stage,x),
                                          compact[h][i].action_probabilities(stage,x))
    raw,seconds=collect_calibration(env,compact,COUNTS,seed+20260924)
    np.savez_compressed(cache/(key+'.npz'),**raw)
    record=dict(source_hash=source_hash(),H=H,seed=seed,p=p,smoke=smoke,covers=encoded,pce=pce,
                calibration_collection_seconds=seconds,
                calibration_members=sum(len(c) for c in compact[1:-1]))
    write_json(path,record)
    return env,ds,compact,raw,record


def run_case(config):
    output,H,seed,phase,smoke=config; root=Path(output); out=root/phase; out.mkdir(exist_ok=True)
    key=f'H{H}_seed{seed}'; case_path=out/(key+'.json')
    if case_path.exists():
        record=json.loads(case_path.read_text())
        if record['source_hash']!=source_hash(): raise RuntimeError('completed case source differs')
        return dict(case=key,phase=phase,rows=len(record['rows']),resumed=True)
    start=perf_counter(); env,ds,covers,raw,cache=prepare_case(root,H,seed,smoke)
    executed_initial=env.training_episodes
    pc=int(cache['pce']['pce_episodes']); ps=cache['pce']['pce_seconds']; members=cache['calibration_members']
    references=[256,512] if smoke else [4096,16384]
    caps={ref:pc+64*members+2*(H-1)*ref for ref in references}
    equal=[np.full(len(c),1/len(c)) for c in covers]
    population=evaluate_weighted_cover(env,covers,equal)
    uc=uniform_policy_covers(env); uw=[np.ones(1) for _ in uc]
    upop=evaluate_weighted_cover(env,uc,uw)
    calibrated=COUNTS if phase=='scan' else [64]
    variants=[]
    for ncal in calibrated:
        tables,frequency_seconds=frequency_table(raw,covers,ds,ncal)
        # JSON round trips turn integer keys into strings.
        cs=cache['calibration_collection_seconds'].get(str(ncal),cache['calibration_collection_seconds'].get(ncal))
        for method in METHODS:
            w,info=choose_weights(covers,tables,method)
            variants.append((method,ncal,covers,w,pc,ncal*members,ps+cs+frequency_seconds+info['optimization_seconds'],population,info))
    variants += [('equal',0,covers,equal,pc,0,ps,population,dict(status='ok',stages=[],failures=[])),
                 ('uniform_actions',0,uc,uw,0,0,0.,upop,dict(status='ok',stages=[],failures=[]))]
    rows=[]; details={}; task_names=['success'] if phase=='scan' else TASKS
    arrays_dir=out/'arrays'; arrays_dir.mkdir(exist_ok=True)
    for method,ncal,selected,w,provider,calibration,overhead_seconds,pop,info in variants:
        configs=[]
        for ref,cap in caps.items():
            configs.append((ref,cap,'total_budget',(cap-provider-calibration)//(H-1)))
            if phase=='scan':
                configs.append((ref,cap,'equal_fit',(cap-pc-128*members)//(H-1)))
        counts=sorted(set(c[3] for c in configs))
        if min(counts)<=0: raise RuntimeError('fixed cap cannot fund prespecified calibration grid')
        buffers,times=collect_histograms(env,selected,w,counts,seed+(120000 if phase=='scan' else 320000))
        mixes,coverage=mixture_diagnostics(pop,w)
        vkey=f'{key}_{method}_n{ncal}'
        np.savez_compressed(arrays_dir/(vkey+'.npz'),**{f'n{n}':b for n,b in buffers.items()})
        fits={}; diagnostics={}
        for n in counts:
            for task in task_names:
                view=TaskView(env,task)
                policies,fit_seconds=fit_histograms(view,ds,buffers[n])
                result=evaluate_responses(view,policies,mixes)
                fits[n,task]=(fit_seconds,result)
                diagnostics[f'{n}_{task}']=dict(predictors=fitted_state(policies),**result)
        for ref,cap,allocation,n in configs:
            total_fitting_seconds=sum(fits[n,t][0] for t in task_names)
            total_seconds=overhead_seconds+times[n]+total_fitting_seconds
            digest=hashlib.sha256(buffers[n].tobytes()).hexdigest()
            for task in task_names:
                fit_seconds,result=fits[n,task]
                rows.append(dict(phase=phase,H=H,seed=seed,method=method,n_cal=ncal,
                    n_reference=ref,allocation=allocation,task=task,budget=cap,n_fit_per_stage=n,
                    provider_episodes=provider,calibration_episodes=calibration,
                    fit_episodes=(H-1)*n,total_episodes=provider+calibration+(H-1)*n,
                    unused_episodes=cap-provider-calibration-(H-1)*n,
                    total_seconds=total_seconds,overhead_seconds=overhead_seconds,
                    collection_seconds=times[n],all_task_fitting_seconds=total_fitting_seconds,
                    task_fitting_seconds=fit_seconds,coverage_ratio=coverage,
                    status=info['status'],provider_fallback_stages=len(cache['pce'].get('empty_stages',[])) if provider else 0,
                    threshold_failures=sum(not s['passes_numerical_threshold'] for s in info['stages']),
                    buffer_sha256=digest,**{k:v for k,v in result.items() if not isinstance(v,list)}))
        details[vkey]=dict(weights=[v.tolist() for v in w],optimizer=info,diagnostics=diagnostics,
                           histogram_file='arrays/'+vkey+'.npz')
        write_json(out/(key+'_progress.json'),dict(source_hash=source_hash(),rows=rows,details=details))
        print(json.dumps(dict(case=key,phase=phase,method=method,n_cal=ncal,completed_rows=len(rows))),flush=True)
    record=dict(source_hash=source_hash(),H=H,seed=seed,phase=phase,smoke=smoke,caps=caps,
                actual_case_seconds=perf_counter()-start,additional_executed_episodes=env.training_episodes-executed_initial,
                rows=rows,details=details)
    write_json(case_path,record)
    with (out/(key+'.csv')).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    return dict(case=key,phase=phase,rows=len(rows),resumed=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True); parser.add_argument('--phase',choices=['scan','reuse'],required=True)
    parser.add_argument('--workers',type=int,default=8); parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(); root=Path(args.output); root.mkdir(parents=True,exist_ok=True)
    (root/args.phase).mkdir(exist_ok=True)
    H=3 if args.smoke else 10; seeds=[100] if args.smoke else list(range(8))
    protocol=dict(version='20260924-v1',source_hash=source_hash(),smoke=args.smoke,H=H,seeds=seeds,
        calibration_counts=COUNTS,calibration_beta=.005,l1_alpha=.01,greedy_iterations=256,
        methods=METHODS+['equal','uniform_actions'],tasks=TASKS,
        fixed_cap='N_PCE + 64 * sum(M_h for h=2..H-1) + 2*(H-1)*n_reference',
        references=[256,512] if args.smoke else [4096,16384],
        equal_fit='floor((fixed_cap-N_PCE-128*sum(M_h))/(H-1))',
        failure_rule='Retain empty provider stages with uniform fallback; retain optimizer failures with equal fallback; charge all attempted work.',
        reuse='All methods reuse one set of stage buffers across all three public reward tasks; episodes counted once.',
        diagnostics='Evaluator-only true dynamic best responses and Bellman residuals; no tuning on these values.',
        numerical='Practical calibration counts are not the theorem sufficient schedule.',
        sample_storage='Raw calibration trajectories; exact integer transition histograms and fitted heads for replay.',
        computational='Batched simulator and finite histograms used for every method in this batch; no cross-batch timing claims.')
    pp=root/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol: raise RuntimeError('protocol/source changed; use a new output directory')
    write_json(pp,protocol)
    configs=[(str(root),H,seed,args.phase,args.smoke) for seed in seeds]
    failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,c):c for c in configs}
        for future in as_completed(futures):
            config=futures[future]
            try: print(json.dumps(future.result()),flush=True)
            except Exception as exc:
                failure=dict(H=config[1],seed=config[2],phase=args.phase,error=str(exc),traceback=traceback.format_exc())
                failures.append(failure); write_json(root/args.phase/f'failure_H{config[1]}_seed{config[2]}.json',failure)
                print(json.dumps(failure),flush=True)
    rows=[]
    for path in sorted((root/args.phase).glob('H*_seed*.csv')):
        with path.open(newline='',encoding='utf-8') as f: rows.extend(csv.DictReader(f))
    if rows:
        with (root/args.phase/'all_results.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    write_json(root/args.phase/'completion.json',dict(source_hash=source_hash(),expected_cases=len(seeds),rows=len(rows),failures=failures))
    if failures: raise SystemExit(1)


if __name__=='__main__': main()

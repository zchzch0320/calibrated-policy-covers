"""Matched-budget roll-in mixture on archived instances and independent confirmation seeds."""
import argparse
import hashlib
import json
import math
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from noisy_bottleneck_study import (
    make_bottleneck, TerminalTask, source_hash, select_weights, save, exact_population,
    collect_calibration, collect_histograms, frequency_table, fit_histograms, evaluate_responses,
    uniform_policy_covers, run_pce, compact_covers, restore_covers)

HERE = Path(__file__).resolve().parent
LANES = HERE.parent / "games" / "outputs" / "formal"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
CAPS = PROTOCOL["caps"]
PRIMARY = PROTOCOL["primary_mix"]
BASE_TAGS = {"lp":"lp_cal256","greedy":"greedy_cal256","uniform":"uniform_actions_cal0"}


def read(path):
    return json.loads(path.read_text())


def counts_for(caps, provider, cal, horizon):
    return [(cap-provider-cal)//(horizon-1) for cap in caps]


def collect_uniform_increment(env, policy, h, amount, rng):
    hist = np.zeros((env.width,env.J,env.width), dtype=np.int64)
    for start in range(0,amount,4096):
        size = min(4096,amount-start)
        xs,actions = env.rollout_batch([policy],np.zeros(size,dtype=int),rng,forced_stage=h)
        idx = (xs[:,h]%env.width*env.J+actions[:,h])*env.width+xs[:,h+1]%env.width
        hist += np.bincount(idx,minlength=hist.size).reshape(hist.shape)
    return hist


def reallocate(env, original, rates, seed, uniforms):
    """Thin disjoint LP increments. Draw independent uniform trajectories for replacements."""
    result = {}
    for rate in rates:
        current = np.zeros_like(next(iter(original.values())))
        data, uniform_draws = {}, {}
        previous, previous_n = None, 0
        kept_uniform = np.zeros(env.H-1,dtype=np.int64)
        generators = [np.random.default_rng(np.random.SeedSequence([seed,20261108,int(rate*100),h]))
                      for h in range(env.H-1)]
        for n,buffer in sorted(original.items()):
            inc = buffer if previous is None else buffer-previous
            assert inc.min()>=0 and np.all(inc.sum(axis=(1,2,3))==n-previous_n)
            for h,rng in enumerate(generators):
                num = int(rng.binomial(n-previous_n,rate))
                removed = rng.multivariate_hypergeometric(inc[h].ravel(),num).reshape(inc[h].shape)
                replacement = collect_uniform_increment(env,uniforms[h][0],h,num,rng)
                current[h] += inc[h]-removed+replacement
                kept_uniform[h] += num
            assert np.all(current.sum(axis=(1,2,3))==n)
            data[n] = current.copy()
            uniform_draws[n] = kept_uniform.tolist()
            previous, previous_n = buffer,n
        result[rate] = data,uniform_draws
    return result


def inspect_cells(env,hist):
    labels = (np.arange(env.width)//(env.S**env.true_coordinate))%env.S
    lanes = np.stack([hist[-1,labels==z].sum(axis=(0,2)) for z in [1,2,3]])
    return dict(empty_cells=int((lanes==0).sum()),min_lane=int(lanes.sum(axis=1).min()),
                lane_visits=lanes.sum(axis=1).tolist())


def evaluate(env, ds, hist, mixtures):
    outcomes = []
    for task in range(4):
        view = TerminalTask(env,task)
        fitted,_ = fit_histograms(view,ds,hist)
        metrics = evaluate_responses(view,fitted,mixtures)
        assert -1e-8<=metrics["true_gap"]<=metrics["certificate"]+1e-8
        outcomes.append(dict(task=task,gap=metrics["true_gap"],certificate=metrics["certificate"],
                             br_residual=metrics["br_residual_sum"]))
    return outcomes


def method_result(name, cap, budget, provider, calibration, n, hist, outcomes):
    used = provider+calibration+9*n
    assert 0<=budget-used<9 and all(np.sum(x)==n for x in hist)
    return dict(method=name,cap=cap,budget=budget,provider=provider,calibration=calibration,
                fit=9*n,used=used,worst=max(v["gap"] for v in outcomes),tasks=outcomes)


def records(env,name,caps,pc,cc,histograms,read_fit,uniform_counts=None):
    output = []
    for c,budget,n in zip(CAPS,caps,counts_for(caps,pc,cc,env.H)):
        hist = histograms[n]
        item=method_result(name,c,budget,pc,cc,n,hist,read_fit(n,hist))
        item.update(inspect_cells(env,hist))
        if uniform_counts is not None: item["replacement_counts"]=uniform_counts[n]
        output.append(item)
    return output


def load_hist(path):
    with np.load(path) as npz:
        return {int(k[1:]):npz[k] for k in npz}


def archived(env,ds,seed,case,out):
    prior=read(case/"provider.json")
    covers=restore_covers(prior["covers"])
    pc=int(prior["pce"]["pce_episodes"]);cc=256*sum(map(len,covers[1:-1]))
    caps=[math.ceil(v*(pc+cc)) for v in CAPS]
    assert caps==read(case/"case.json")["caps"]
    lp=read(case/"lp_cal256_fits.json")
    matrices,_,_=exact_population(env,covers,ds)
    uniform=uniform_policy_covers(env)
    um,_,_=exact_population(env,uniform,ds)
    qlp=[d@w for d,w in zip(matrices,lp["weights"])]
    rows=[]
    for method,tag in BASE_TAGS.items():
        hist=load_hist(case/(tag+"_histograms.npz"))
        fits=read(case/(tag+"_fits.json"))["fits"]
        def from_saved(n,buffer):
            result=[]
            for t in range(4):
                m=fits[f"n{n}_task{t}"]["metrics"]
                result.append(dict(task=t,gap=m["true_gap"],certificate=m["certificate"],br_residual=m["br_residual_sum"]))
            return result
        rows.extend(records(env,method,caps,0 if method=="uniform" else pc,0 if method=="uniform" else cc,hist,from_saved))
        if method=="lp" and seed==20000:
            n=max(hist)
            replay=evaluate(env,ds,hist[n],qlp)
            assert max(abs(a["gap"]-b["gap"]) for a,b in zip(replay,from_saved(n,hist[n])))<1e-9
    oldhist=load_hist(case/"lp_cal256_histograms.npz")
    mixes=PROTOCOL["original_secondary_mixes"]+[PRIMARY]
    mixed=reallocate(env,oldhist,mixes,seed,uniform)
    for rate,(hist,nu) in mixed.items():
        q=[(1-rate)*p+rate*u[:,0] for p,u in zip(qlp,um)]
        tag="mix"+str(round(100*rate))
        rows.extend(records(env,tag,caps,pc,cc,hist,lambda n,h:evaluate(env,ds,h,q),nu))
        np.savez_compressed(out/(tag+".npz"),**{f"n{n}":h for n,h in hist.items()})
    return rows


def holdout(env,ds,seed,out):
    start=perf_counter()
    if not (out/"provider.json").exists():
        env.progress_path=out/"provider_progress.json";env.provider_start=start
        covers,pce=run_pce(env,ds,np.random.default_rng(seed+19200000),64,24,24,.15,.4)
        env.progress_path=None
        pce["empty_stages"]=[h for h,c in enumerate(covers) if not c]
        unif=uniform_policy_covers(env)
        encoded,covers=compact_covers([c or unif[h] for h,c in enumerate(covers)])
        save(out/"provider.json",dict(covers=encoded,pce=pce))
    else:
        saved=read(out/"provider.json");covers=restore_covers(saved["covers"]);pce=saved["pce"]
    if (out/"calibration.npz").exists():
        with np.load(out/"calibration.npz") as raw:
            tables=frequency_table(raw,covers,ds,256,4)[0]
    else:
        raw,_=collect_calibration(env,covers,[64,256],seed+19300000)
        np.savez_compressed(out/"calibration.npz",**raw)
        tables=frequency_table(raw,covers,ds,256,4)[0]
    pc=int(pce["pce_episodes"]);cc=256*sum(map(len,covers[1:-1]))
    caps=[math.ceil(c*(pc+cc)) for c in CAPS]
    lp,lp_info=select_weights(covers,tables,"lp");greedy,g_info=select_weights(covers,tables,"greedy")
    unif=uniform_policy_covers(env)
    mats,_,_=exact_population(env,covers,ds); um,_,_=exact_population(env,unif,ds)
    combined=[c+u for c,u in zip(covers,unif)]
    designs=[("lp",covers,lp,mats,pc,cc),("greedy",covers,greedy,mats,pc,cc),
             ("uniform",unif,[np.ones(1) for _ in unif],um,0,0),
             ("mix10",combined,[np.r_[(1-PRIMARY)*w,PRIMARY] for w in lp],
              [np.column_stack((d,u)) for d,u in zip(mats,um)],pc,cc)]
    rows=[]
    for name,lib,weights,matrices,provider,cal in designs:
        path=out/(name+"_rows.json")
        if not path.exists():
            nfit=counts_for(caps,provider,cal,env.H)
            before=env.training_episodes
            hist,_=collect_histograms(env,lib,weights,nfit,seed+19400000)
            assert env.training_episodes-before==9*max(nfit)
            np.savez_compressed(out/(name+".npz"),**{f"n{n}":h for n,h in hist.items()})
            q=[d@w for d,w in zip(matrices,weights)]
            save(path,records(env,name,caps,provider,cal,hist,lambda n,h:evaluate(env,ds,h,q)))
        rows.extend(read(path))
        print(json.dumps(dict(seed=seed,phase=name,seconds=perf_counter()-start)),flush=True)
    save(out/"diagnostics.json",dict(lp=lp_info,greedy=g_info,empty_stages=pce["empty_stages"]))
    return rows


def one(job):
    panel,seed,root,stamp=job
    out=Path(root)/str(seed);out.mkdir(exist_ok=True)
    if (out/"case.json").exists():
        result=read(out/"case.json");assert result["hash"]==stamp;return result
    env,ds=make_bottleneck(10,4,seed);start=perf_counter()
    if panel=="original": rows=archived(env,ds,seed,LANES/f"noisy_H10_A4_seed{seed}",out)
    else: rows=holdout(env,ds,seed,out)
    result=dict(panel=panel,seed=seed,hash=stamp,seconds=perf_counter()-start,rows=rows)
    save(out/"case.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=["original","holdout"]);p.add_argument("--workers",type=int,default=16)
    args=p.parse_args()
    assert source_hash()==PROTOCOL["base_hash"]
    stamp=hashlib.sha256(Path(__file__).read_bytes()+(HERE/"protocol.json").read_bytes()).hexdigest()
    out=HERE/args.panel;out.mkdir(exist_ok=True)
    if (out/"version.json").exists(): assert read(out/"version.json")["hash"]==stamp
    save(out/"version.json",dict(hash=stamp,base=source_hash()))
    lo,hi=PROTOCOL["original_seeds" if args.panel=="original" else "independent_seeds"]
    errors=[];done=0;start=perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        fs={pool.submit(one,(args.panel,i,str(out),stamp)):i for i in range(lo,hi+1)}
        for fut in as_completed(fs):
            try:
                result=fut.result();done+=1
                print(json.dumps(dict(seed=result["seed"],seconds=result["seconds"],completed=done)),flush=True)
            except Exception:
                errors.append(dict(seed=fs[fut],error=traceback.format_exc()));print(errors[-1],flush=True)
    save(out/"completion.json",dict(done=done,failures=errors,seconds=perf_counter()-start))
    if errors: raise SystemExit(1)

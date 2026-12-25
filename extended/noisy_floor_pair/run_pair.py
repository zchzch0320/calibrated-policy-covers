"""Frozen paired test. The parent experiments supply unchanged methods and metrics."""
import hashlib
import json
import math
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import t
import run_mix as ref

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text())
OUT = HERE / "results"
ARMS = ("lp", "greedy")
SEEDS = range(P["fresh_inclusive_seeds"][0], P["fresh_inclusive_seeds"][1] + 1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase(out, name, **kw):
    ref.save(out / "phase.json", dict(phase=name, **kw))


def paired_buffers(env, ds, covers, tables, caps, pc, cc, seed, out):
    unif = ref.uniform_policy_covers(env)
    combined = [c + u for c, u in zip(covers, unif)]
    # Both optimizers receive the same actual object, before evaluator diagnostics.
    weights = {arm: ref.select_weights(covers, tables, arm) for arm in ARMS}
    mats, _, _ = ref.exact_population(env, covers, ds)
    um, _, _ = ref.exact_population(env, unif, ds)
    counts = ref.counts_for(caps, pc, cc, env.H)
    rows = []
    for arm in ARMS:
        phase(out, "fitting", arm=arm)
        base, diag = weights[arm]
        rho = P["rates"][arm]
        mixed = [np.r_[(1-rho)*w, rho] for w in base]
        assert all(len(w)==len(c) and abs(w.sum()-1)<1e-10 for w,c in zip(mixed,combined))
        ref.save(out / (arm+"_weights.json"), dict(base=[w.tolist() for w in base],diagnostics=diag))
        started = env.training_episodes
        hist, _ = ref.collect_histograms(env, combined, mixed, counts, seed+19400000)
        assert env.training_episodes-started == (env.H-1)*max(counts)
        np.savez_compressed(out / (arm+".npz"), **{"n"+str(n):h for n,h in hist.items()})
        q = [(1-rho)*(d@w)+rho*u[:,0] for d,w,u in zip(mats,base,um)]
        rows.extend(ref.records(env, arm, caps, pc, cc, hist, lambda n,h:ref.evaluate(env,ds,h,q)))
    for i in range(len(caps)):
        a,b=rows[i],rows[len(caps)+i]
        for k in ("budget","used","fit","provider","calibration","cap"):
            assert a[k]==b[k]
    return rows


def one(seed):
    out = OUT / str(seed)
    out.mkdir(exist_ok=True)
    if (out/"case.json").exists():
        return ref.read(out/"case.json")["seed"]
    start = perf_counter()
    env, ds = ref.make_bottleneck(*P["setting"],seed)
    if not (out/"provider.json").exists():
        phase(out,"provider")
        env.progress_path=out/"provider_progress.json";env.provider_start=start
        covers,pce=ref.run_pce(env,ds,np.random.default_rng(seed+19200000),64,24,24,.15,.4)
        env.progress_path=None
        pce["empty_stages"]=[i for i,c in enumerate(covers) if not c]
        uniform=ref.uniform_policy_covers(env)
        encoded,covers=ref.compact_covers([c or uniform[i] for i,c in enumerate(covers)])
        ref.save(out/"provider.json",dict(covers=encoded,pce=pce))
    else:
        prior=ref.read(out/"provider.json");covers=ref.restore_covers(prior["covers"]);pce=prior["pce"]
    phase(out,"calibration")
    if not (out/"calibration.npz").exists():
        raw,_=ref.collect_calibration(env,covers,[64,256],seed+19300000)
        tmp=out/"calibration.tmp.npz"
        np.savez_compressed(tmp,**raw);tmp.replace(out/"calibration.npz")
    with np.load(out/"calibration.npz") as raw:
        tables=ref.frequency_table(raw,covers,ds,256,4)[0]
    pc=int(pce["pce_episodes"]);cc=256*sum(map(len,covers[1:-1]))
    caps=[math.ceil(v*(pc+cc)) for v in P["caps"]]
    rows=paired_buffers(env,ds,covers,tables,caps,pc,cc,seed,out)
    ref.save(out/"case.json",dict(seed=seed,seconds=perf_counter()-start,rows=rows,
             shared_provider_sha256=digest(out/"provider.json"),shared_calibration_sha256=digest(out/"calibration.npz")))
    phase(out,"complete")
    return seed


def summarize():
    cases=[ref.read(OUT/str(s)/"case.json") for s in SEEDS]
    by={(c["seed"],r["method"],r["cap"]):r for c in cases for r in c["rows"]}
    assert len(by)==32*2*3
    result={}
    for cap in P["caps"]:
        arms=[[by[s,a,cap] for s in SEEDS] for a in ARMS]
        d=np.array([a["worst"]-b["worst"] for a,b in zip(*arms)])
        miss=np.array([[r["empty_cells"]>0 for r in rows] for rows in arms])
        item=dict(mean_gap={a:float(np.mean([r["worst"] for r in rows])) for a,rows in zip(ARMS,arms)},
                  empty_seeds={a:int(x.sum()) for a,x in zip(ARMS,miss)},
                  empty_lp_only=int((miss[0]&~miss[1]).sum()),empty_greedy_only=int((miss[1]&~miss[0]).sum()))
        if cap==P["primary_cap"]:
            m=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(len(d)))
            rad=float(t.ppf(.975,len(d)-1))*se
            item.update(paired_diff=m,ci95=[m-rad,m+rad],p=float(2*t.sf(abs(m/se),len(d)-1)) if se else float(m==0))
        result[str(cap)]=item
    ref.save(OUT/"summary.json",result)


def validate():
    assert ref.source_hash()==P["base_hash"]
    assert hashlib.sha256(Path(ref.__file__).read_bytes()+(ref.HERE/"protocol.json").read_bytes()).hexdigest()==P["prior_runner_and_protocol"]
    assert P["caps"]==ref.CAPS and P["setting"]==[10,4] and P["rates"]=={"lp":.1,"greedy":.1} and len(SEEDS)==32


if __name__=="__main__":
    validate()
    if sys.argv[1:]==["--smoke"]:
        import tempfile
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            env,ds=ref.make_bottleneck(10,4,912345)
            cv=ref.uniform_policy_covers(env)
            cv=[c+c for c in cv]
            data,_=ref.collect_calibration(env,cv,[8],912345)
            tables=ref.frequency_table(data,cv,ds,8,4)[0]
            rows=paired_buffers(env,ds,cv,tables,[9*8,9*32,9*64],0,0,912345,Path(temp))
            assert len(rows)==6 and all(len(r["tasks"])==4 for r in rows)
        print("Paired budget, roll-in, fitting, gap and cell smoke checks passed.",flush=True)
    else:
        OUT.mkdir(exist_ok=True)
        version=dict(runner=digest(Path(__file__)),protocol=digest(HERE/"protocol.json"),base=ref.source_hash())
        if (OUT/"version.json").exists(): assert ref.read(OUT/"version.json")==version
        ref.save(OUT/"version.json",version)
        workers=int(sys.argv[1]);start=perf_counter();errors=[];done=0
        print(json.dumps(dict(workers=workers,seeds=[min(SEEDS),max(SEEDS)],version=version)),flush=True)
        with ProcessPoolExecutor(workers) as pool:
            fs={pool.submit(one,s):s for s in SEEDS}
            for f in as_completed(fs):
                try:
                    s=f.result();done+=1;print(json.dumps(dict(seed=s,done=done,seconds=perf_counter()-start)),flush=True)
                except Exception:
                    errors.append(dict(seed=fs[f],error=traceback.format_exc()));print(errors[-1],flush=True)
        ref.save(OUT/"completion.json",dict(done=done,failures=errors,seconds=perf_counter()-start))
        if errors: raise SystemExit(1)
        summarize()

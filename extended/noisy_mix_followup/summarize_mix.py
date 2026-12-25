"""Report all seed panels, including unsuccessful seeds and predeclared comparisons."""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path
from scipy.stats import t


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main(root):
    complete=json.loads((root/"completion.json").read_text())
    assert complete["done"]==32 and not complete["failures"]
    cases=[json.loads(p.read_text()) for p in sorted(root.glob("*/case.json"))]
    assert len(cases)==len({x["seed"] for x in cases})==32
    methods=["lp","greedy","uniform","mix10"]
    if root.name=="original":methods+=["mix2","mix5"]
    keyed={}
    seedrows=[]
    for case in cases:
        for row in case["rows"]:
            key=(case["seed"],row["method"],row["cap"])
            assert key not in keyed and len(row["tasks"])==4
            assert all(v["gap"]<=v["certificate"]+1e-8 for v in row["tasks"])
            assert {v["task"] for v in row["tasks"]}==set(range(4))
            assert row["used"]==row["provider"]+row["calibration"]+row["fit"]
            assert 0<=row["budget"]-row["used"]<9
            assert row["worst"]==max(x["gap"] for x in row["tasks"])
            keyed[key]=row
            seedrows.append(dict(seed=case["seed"],**{k:v for k,v in row.items() if isinstance(v,(int,float,str))}))
    seeds=[x["seed"] for x in cases]
    summaries=[]
    for cap in [1.25,2,5]:
        for seed in seeds:
            comp=[keyed[seed,m,cap] for m in methods]
            assert len({r["budget"] for r in comp})==1
            assert len({(r["provider"],r["calibration"],r["fit"]) for r in comp if r["method"]!="uniform"})==1
            assert keyed[seed,"uniform",cap]["provider"]==keyed[seed,"uniform",cap]["calibration"]==0
        for method in methods:
            rows=[keyed[s,method,cap] for s in seeds]
            summaries.append(dict(cap=cap,method=method,n=32,mean_gap=st.mean(r["worst"] for r in rows),
                  median_gap=st.median(r["worst"] for r in rows),empty_seeds=sum(r["empty_cells"]>0 for r in rows),
                  median_min_lane=st.median(r["min_lane"] for r in rows)))
    assert len(keyed)==len(seeds)*len(methods)*3
    pairs=[]
    for ctrl in ["lp","greedy","uniform"]:
        ds=[keyed[s,"mix10",5]["worst"]-keyed[s,ctrl,5]["worst"] for s in seeds]
        m=st.mean(ds);se=st.stdev(ds)/math.sqrt(len(ds));radius=t.ppf(.975,31)*se
        pairs.append(dict(comparator=ctrl,diff=m,low=m-radius,high=m+radius,p=2*t.sf(abs(m/se),31),
                          wins=sum(v<0 for v in ds),ties=sum(v==0 for v in ds)))
    last=0
    for j,r in enumerate(sorted(pairs,key=lambda x:x["p"])):
        last=max(last,min(1,(3-j)*r["p"]));r["holm"]=last
    write_csv(root/"summary.csv",summaries);write_csv(root/"primary.csv",pairs);write_csv(root/"per_seed.csv",seedrows)
    for r in pairs:print(r)


if __name__=="__main__":main(Path(sys.argv[1]))

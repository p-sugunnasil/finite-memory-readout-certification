"""Reconstruct counts, selection and finite-population limits from frozen cluster outputs."""
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.stats import hypergeom

METHODS=("identity","unrestricted","sharp","norm","spectral","pairwise","replay")
EVENTS=METHODS[2:]
M,N=2000,10000
A=.025/960
def demand(value,message):
    if not value: raise ValueError(message)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(path):
    with path.open(encoding="utf8",newline="") as f: return list(csv.DictReader(f))
def dump(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0])); w.writeheader(); w.writerows(rows)
@lru_cache(maxsize=None)
def certified_count(k):
    # Inversion as a monotone search on the full integer support; verify boundary by CDF.
    low,high=k,N-M+k
    while low<high:
        u=(low+high+1)//2
        if hypergeom.cdf(k,N,u,M)>A: low=u
        else: high=u-1
    demand(hypergeom.cdf(k,N,low,M)>A,"Tail at accepted upper count")
    if low<N-M+k: demand(hypergeom.cdf(k,N,low+1,M)<=A,"Tail above accepted upper count")
    return (low-k)/(N-M)
def summarize(folder,out):
    man=json.loads((folder/"run_manifest.json").read_text(encoding="utf8"))
    demand(man["mode"]=="full" and man["scientific"] and man["status"]=="complete","Scientific mode")
    for file,h in man["files"].items():
        demand(sha(folder/file)==h,f"Changed artifact {file}")
    grid=read(folder/"candidate_grid.csv")
    selected=read(folder/"selected.csv")
    nets=json.loads((folder/"networks.json").read_text(encoding="utf8"))
    demand(len(grid)==204 and len(selected)==168 and len(nets)==3,"Coverage")
    keys={(seed,shift) for seed in ("3101","3102","3103") for shift in ("-45","-25","25","45")}
    demand({(r["seed"],r["shift"]) for r in grid}==keys,"Key roster")
    for key in keys:
        rows=[r for r in grid if (r["seed"],r["shift"])==key]
        demand(len(rows)==17 and rows[0]["candidate"]=="identity","Candidate roster")
        for r in rows:
            demand(int(r["old_n"])==8000 and int(r["new_n"])==4000,"Scoring N")
            demand(int(r["old_correct"])-int(r["old_correct_before"])==int(r["old_wrong_to_correct"])-int(r["old_correct_to_wrong"]),"Accuracy deltas")
            demand(int(r["old_probe_event_replay"])==int(r["old_disagreements"]),"Old disagreement count")
            demand(abs(int(r["new_correct"])/4000-float(r["new_accuracy"]))<1e-12,"New accuracy")
            for name in EVENTS:
                want=0.0 if r["candidate"]=="identity" else certified_count(int(r["k_"+name]))
                demand(abs(want-float(r["U_"+name]))<1e-12,"Complement risk bound")
        for budget in (.05,.1):
            for method in METHODS:
                if method=="identity": feasible=rows[:1]
                elif method=="unrestricted": feasible=rows
                else: feasible=[r for r in rows if float(r["U_"+method])<=budget]
                best=min(feasible,key=lambda c:float(c["adapt_ce"]))
                match=[s for s in selected if (s["seed"],s["shift"])==key and float(s["budget"])==budget and s["policy"]==method]
                demand(len(match)==1 and best["candidate"]==match[0]["candidate"],"Policy selection")
                demand(len(feasible)-1==int(match[0]["feasible_nonidentity"]),"Feasible count")
                for k in ("new_ce","new_accuracy","old_disagreements","old_correct_to_wrong","old_wrong_to_correct"):
                    demand(match[0][k]==best[k],"Copied scores")
    summary=[]
    for budget in (.05,.1):
        for method in METHODS:
            rows=[r for r in selected if float(r["budget"])==budget and r["policy"]==method]
            demand(len(rows)==12,"Conditional denominator")
            def values(k): return [float(r[k]) for r in rows]
            summary.append(dict(budget=budget,method=method,n=12,
               nonidentity=sum(int(r["is_nonidentity"]) for r in rows),
               nonidentity_ce_improves=sum(int(r["is_nonidentity"]) and int(r["new_ce_improved"]) for r in rows),
               nonidentity_ce_improves_within_budget=sum(int(r["is_nonidentity"]) and int(r["new_ce_improved"]) and not int(r["observed_budget_violation"]) for r in rows),
               old_budget_violations=sum(int(r["observed_budget_violation"]) for r in rows),
               new_accuracy_improves=sum(x>1e-9 for x in values("new_accuracy_gain_pp")),
               mean_new_ce_gain=mean(values("new_ce_improvement")),mean_new_accuracy_gain_pp=mean(values("new_accuracy_gain_pp")),
               mean_old_disagreement_pct=100*mean(values("old_fraction_changed")),max_old_disagreement_pct=100*max(values("old_fraction_changed")),
               mean_feasible_nonidentity=mean(values("feasible_nonidentity")),mean_old_accuracy_pct=100*mean(values("old_accuracy")),
               mean_old_accuracy_gain_pp=mean(values("old_accuracy_gain_pp")),
               mean_old_negative_flips=mean(values("old_correct_to_wrong")),mean_old_positive_flips=mean(values("old_wrong_to_correct")),
               worst_new_ce=max(values("new_ce"))))
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"policies.csv",summary)
    detail=[]
    for seed,shift in sorted(keys,key=lambda k:(int(k[0]),int(k[1]))):
        for budget in (.05,.1):
            rs={r["policy"]:r for r in selected if (r["seed"],r["shift"])==(seed,shift) and float(r["budget"])==budget}
            row=dict(seed=seed,shift=shift,budget=budget)
            for name in METHODS:
                for k in ("candidate","angle","old_fraction_changed","new_ce_improvement","new_accuracy_gain_pp","old_correct_to_wrong","old_wrong_to_correct","certified_upper"):
                    row[name+"_"+k]=rs[name][k]
            detail.append(row)
    dump(out/"conditions.csv",detail)
    total=dict(manifest_sha256=sha(folder/"run_manifest.json"),grid_rows=len(grid),selection_rows=len(selected),
               inverted_distinct_counts=certified_count.cache_info().currsize,
               geometry_norm_choice_differences=sum(r["sharp_candidate"]!=r["norm_candidate"] for r in detail),
               memory=nets,selection_roster_verified=True,summary_sha256=sha(out/"policies.csv"),condition_sha256=sha(out/"conditions.csv"))
    (out/"audit.json").write_text(json.dumps(total,indent=2,allow_nan=False),encoding="utf8")
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("folder",type=Path);parser.add_argument("out",type=Path)
    a=parser.parse_args();summarize(a.folder,a.out)

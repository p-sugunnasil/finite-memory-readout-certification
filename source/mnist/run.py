"""Scientific and timing entries for prospective nonlinear old-head transfer."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np
import scipy
from bounds import ALPHA, EVENTS, M, N, flags, memory, old_features, proposals, risk_bound
from network import Network, array_hash, check, loss, partition, pixels, softmax

ARTICLE=Path("Manuscript/ICLR_theory")
RAW=Path("Data/mnist/Origin/keras-v1/mnist.npz")
PLAN=Path("source/mnist/protocol.md")
PINNED={RAW:"731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
        PLAN:"da9fcb6062c4a7ed2931131f29b85bfa5e54dd8c57891efd65d7c0962c45f1aa"}
BUDGETS=(.05,.10)
POLICIES=("identity","unrestricted",*EVENTS)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def dump(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n",encoding="utf8")

def table(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,columns)
        w.writeheader();w.writerows(rows)

def seeds_and_shifts(pilot):
    return ([91901],[-35,-15,15,35]) if pilot else ([3101,3102,3103],[-45,-25,25,45])

def prepare(topic,pilot):
    for rel,expected in PINNED.items():
        check(sha(topic/rel)==expected,f"Input identity mismatch {rel}")
    with np.load(topic/RAW,allow_pickle=False) as source:
        x,y=source["x_train"],source["y_train"]
        check(x.shape==(60000,28,28) and y.shape==(60000,) and y.dtype==np.uint8,"Training schema")
        ids=partition(y)
        if pilot:
            pool_x,pool_y=x[ids["pilot_pool"]],y[ids["pilot_pool"]]
        else:
            pool_x,pool_y=source["x_test"],source["y_test"]
    check(pool_x.shape==(10000,28,28) and pool_y.shape==(10000,) and pool_y.dtype==np.uint8,"Old frame schema")
    order=np.random.default_rng(829253).permutation(N)
    cal,hidden=order[:M],order[M:]
    check(len(np.unique(order))==N and not np.intersect1d(cal,hidden).size,"Old calibration isolation")
    return x,y,ids,pool_x,pool_y,cal,hidden

def risk_counts(state,candidates,covered):
    all_counts=[]
    for p in candidates:
        events,_=flags(state,p)
        counts={k:int(v.sum()) for k,v in events.items()}
        bounds={k:(risk_bound(v) if p.angle else 0.) for k,v in counts.items()}
        if covered:
            for key in ("sharp","norm"):
                check(not np.any(events["replay"]&~events[key]),"Geometry implication")
            check(counts["replay"]<=counts["spectral"]<=counts["sharp"]<=counts["norm"],"Risk ladder")
        all_counts.append((counts,bounds))
    return all_counts

def choices(candidates,quantities):
    selected={}
    for beta in BUDGETS:
        for method in POLICIES:
            if method=="identity":
                feasible=[0]
            elif method=="unrestricted":
                feasible=list(range(len(candidates)))
            else:
                feasible=[i for i,(_,bounds) in enumerate(quantities) if bounds[method]<=beta]
            best=min(feasible,key=lambda i:candidates[i].ce)
            selected[beta,method]=best,len(feasible)-1
    return selected

def heldout_row(p,state,y,nh,ny):
    events,pred=flags(state,p)
    orig=state["original"]
    correct=orig==y
    now=pred==y
    new=nh@(state["c"]@p.w).T+state["b"]
    return dict(old_n=len(y),old_correct=int(now.sum()),old_accuracy=float(now.mean()),
                old_correct_before=int(correct.sum()),old_disagreements=int(events["replay"].sum()),
                old_fraction_changed=float(events["replay"].mean()),
                old_correct_to_wrong=int((correct&~now).sum()),old_wrong_to_correct=int((~correct&now).sum()),
                new_n=len(ny),new_correct=int((new.argmax(axis=1)==ny).sum()),
                new_accuracy=float((new.argmax(axis=1)==ny).mean()),new_ce=loss(new,ny),
                **{f"old_probe_event_{key}":int(val.sum()) for key,val in events.items()})

def run_network(data,seed,shifts,pilot,out):
    x,y,ids,pool_x,pool_y,cal,hidden=data
    net=Network(seed)
    train=ids["train"];bank=ids["bank"];adapt=ids["adapt"]
    t0=time.perf_counter()
    trace=net.fit(pixels(x[train]),y[train],10)
    train_seconds=time.perf_counter()-t0
    c,b=net.centered_head()
    bank_h=net.features(pixels(x[bank]))
    mem=memory(bank_h,y[bank],c,b,seed)
    # First construct all candidates without access to any calibration or probe feature.
    schedules={}
    for angle in shifts:
        ha=net.features(pixels(x[adapt],angle))
        schedules[angle]=proposals(ha,y[adapt],c,b,mem)
    clean_cal=old_features(net.features(pixels(pool_x[cal])),c,b)
    selector={}
    for angle in shifts:
        q=risk_counts(clean_cal,schedules[angle],mem.description["confidence_event"])
        selector[angle]=q,choices(schedules[angle],q)
    del clean_cal
    # All policy choices are fixed before encoding or scoring the old or shifted probes.
    hidden_state=old_features(net.features(pixels(pool_x[hidden])),c,b)
    probe=ids["bank" if pilot else "new_probe"]
    grid=[];selected=[]
    for angle in shifts:
        new_h=net.features(pixels(x[probe],angle))
        candidates=schedules[angle]
        quantities,winners=selector[angle]
        records=[]
        for i,p in enumerate(candidates):
            counts,bounds=quantities[i]
            row=dict(seed=seed,shift=angle,candidate=p.name,family=p.family,angle=p.angle,
                     plane_sha256=array_hash(p.plane.astype("<f8")),matrix_sha256=array_hash(p.w.astype("<f8")),
                     adapt_ce=p.ce,**p.geometry,**{f"D_{k}":v for k,v in p.thresholds.items()},
                     **{f"k_{k}":v for k,v in counts.items()},**{f"U_{k}":v for k,v in bounds.items()},
                     **heldout_row(p,hidden_state,pool_y[hidden],new_h,y[probe]))
            records.append(row)
        reference=records[0]
        for row in records:
            row["new_accuracy_gain_pp"]=100*(row["new_accuracy"]-reference["new_accuracy"])
            row["new_ce_improvement"]=reference["new_ce"]-row["new_ce"]
            row["old_accuracy_gain_pp"]=100*(row["old_correct"]-reference["old_correct"])/row["old_n"]
        grid.extend(records)
        for (beta,method),(i,nontrivial_feasible) in winners.items():
            selected.append(dict(**records[i],budget=beta,policy=method,
                certified_upper=(quantities[i][1][method] if method in EVENTS else 0. if method=="identity" else None),
                feasible_nonidentity=nontrivial_feasible,is_nonidentity=int(i!=0),
                observed_budget_violation=int(records[i]["old_fraction_changed"]>beta+1e-12),
                new_ce_improved=int(records[i]["new_ce_improvement"]>1e-12)))
    # Store weights and candidate rotations for independent prediction reconstruction.
    np.savez_compressed(out/f"weights_{seed}.npz",
                        **{f"p{i}":a for i,a in enumerate(net.params)})
    np.savez_compressed(out/f"planes_{seed}.npz",
                        **{f"shift_{angle}_{p.name}":p.w for angle in shifts for p in schedules[angle]})
    desc=dict(seed=seed,fit_trace=trace,memory=mem.description,
              train_seconds=train_seconds,network_work_seconds=time.perf_counter()-t0)
    return grid,selected,desc

def run(topic,out,mode):
    start=time.perf_counter();pilot=mode=="pilot"
    out.mkdir(exist_ok=True,parents=True)
    check(not any(out.iterdir()),"Fresh output slot required")
    # Exclusive acquisition also prevents colliding launches.
    with (out/"started.json").open("x",encoding="utf8") as f:
        json.dump(dict(mode=mode,job=os.getenv("SLURM_JOB_ID")),f)
    data=prepare(topic,pilot)
    x,y,ids,pool_x,pool_y,cal,hidden=data
    np.savez_compressed(out/"splits.npz",**ids,old_pool_cal=cal,old_pool_probe=hidden)
    setup=time.perf_counter()-start
    seeds,shifts=seeds_and_shifts(pilot)
    rows=[];selected=[];metadata=[]
    for seed in seeds:
        gr,ss,info=run_network(data,seed,shifts,pilot,out)
        rows.extend(gr);selected.extend(ss);metadata.append(info)
        print(json.dumps(dict(seed=seed,fit_seconds=info["train_seconds"])),flush=True)
    check(len(rows)==len(seeds)*4*17 and len(selected)==len(seeds)*4*2*7,"Coverage mismatch")
    table(out/"candidate_grid.csv",rows);table(out/"selected.csv",selected)
    dump(out/"networks.json",metadata)
    elapsed=time.perf_counter()-start
    work=sum(t["network_work_seconds"] for t in metadata)
    # Serialize/export overhead is linked to number of networks, keep only setup fixed.
    estimate=setup+3*(elapsed-setup) if pilot else elapsed
    here=Path(__file__).resolve().parent
    m=dict(article="ICLR_theory",study="MNIST_nonlinear_readout",status="complete",mode=mode,
           pilot=pilot,scientific=not pilot,slurm_job=os.getenv("SLURM_JOB_ID"),conda=os.getenv("CONDA_DEFAULT_ENV"),
           inputs={p.as_posix():h for p,h in PINNED.items()},
           source={f.name:sha(f) for f in sorted(here.glob("*.py"))},
           old_frame="disjoint_training_surrogates" if pilot else "official_MNIST_test_simple_random_complement",
           seeds=seeds,shifts=shifts,budgets=list(BUDGETS),rows=len(rows),selected_rows=len(selected),
           conditional_hypergeom_alpha=ALPHA,confidence_family_events=960,confidence_memory_events=3,
           numpy=np.__version__,scipy=scipy.__version__,python=sys.version,executable=sys.executable,host=platform.node(),
           timing=dict(setup_seconds=setup,network_seconds=work,elapsed_seconds=elapsed,
                       full_projection_seconds=estimate),
           files={f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()})
    dump(out/"run_manifest.json",m)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--topic",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",choices=("pilot","full"),required=True)
    args=parser.parse_args()
    run(args.topic.resolve(),args.out.resolve(),args.mode)


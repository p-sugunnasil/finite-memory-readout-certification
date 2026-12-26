"""Held-out period-four classifier check for readout-retention experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

ARTICLE=Path("Manuscript/ICLR_theory")
PRIMARY=Path("data/archived/geometry")
ORIGINAL=Path("source/geometry")
PLAN=Path("source/fixed_head/protocol.md")
PLAN_SHA="094ec34f3a64d1e1bfd423ad707909b08e1219a771c74162e1e2eac2d51978de"
PRIMARY_SHA="8776be44f150372b6fdede20e5baac48595219bf177fe3adf5459c22c131b1af"
METHODS=("sharp","plugin","full_ball","oracle")
THRESHOLDS=np.array([.01,.025,.05,.1,.25,.5,1.,2.,4.,8.])
TOL=1e-8

def require(ok,message):
    if not ok: raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def row_hash(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()

def out_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def get_source(topic):
    manifest_path=topic/PRIMARY/"run_manifest.json"
    require(sha(manifest_path)==PRIMARY_SHA,"Unrecognized original run")
    primary=json.loads(manifest_path.read_text(encoding="utf8"))
    inputs={str(PLAN.as_posix()):PLAN_SHA,(PRIMARY/"run_manifest.json").as_posix():PRIMARY_SHA,
            (PRIMARY/"case_results.csv").as_posix():primary["files"]["case_results.csv"],
            (ORIGINAL/"model.py").as_posix():primary["source_sha256"],
            (ORIGINAL/"config.json").as_posix():primary["config_sha256"],**primary["inputs"]}
    for name,expected in inputs.items(): require(sha(topic/name)==expected,"Changed input "+name)
    path=topic/ORIGINAL/"model.py"
    spec=importlib.util.spec_from_file_location("base_t2v02",path)
    model=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model,primary,inputs

def make_cohort(path,gas,pilot,model):
    bank,plane,phi=model.real_bank(path,gas)
    with np.load(path,allow_pickle=False) as z:
        period=z["period"]
        first=np.flatnonzero(period==1)
        future=np.flatnonzero(period==4)
        idx=first[np.arange(len(future))%len(first)] if pilot else future
        cols=12 if gas else 7
        raw=z["X"]
        old=raw[first,:cols].astype(float)
        study=raw[idx,:cols].astype(float)
        label=z["y"]
        y=label[idx].astype(int)
        old_y=label[first].astype(int)
        rowids=z["row_id"]
        heldout_ids=rowids[future]
        scored_ids=rowids[idx]
    require(len(future)>0 and len(np.unique(heldout_ids))==len(future),"Period-four identity")
    require(not np.intersect1d(first,future).size,"Chronological isolation")
    mean=old.mean(axis=0)
    scale=np.maximum(old.std(axis=0),1e-8)
    design=(old-mean)/scale
    x=(study-mean)/scale
    classes=6 if gas else 2
    labels=np.eye(classes)[old_y]
    bias=labels.mean(axis=0)
    coefs=np.linalg.solve(design.T@design/len(design)+.01*np.eye(cols),design.T@(labels-bias)/len(design))
    c=coefs.T.copy()
    c-=c.mean(axis=0)
    bias=bias-bias.mean()
    base=x@c.T+bias
    pred=base.argmax(axis=1)
    top=np.sort(base,axis=1)[:,-2:]
    margins=top[:,1]-top[:,0]
    cumulative=(margins[:,None]<=THRESHOLDS).mean(axis=0)
    moment=x.T@x/len(x)
    kappa=float(np.linalg.eigvalsh(moment)[-1])
    require(np.isfinite(x).all() and np.isfinite(c).all() and np.all(margins>=0),"Finite readout")
    vals,vecs=model.spectrum(bank.T@bank/len(bank))
    summary=dict(rows=len(x),label_counts=np.bincount(y,minlength=classes).tolist(),features=cols,
        period_four_id_sha256=row_hash(heldout_ids),scored_ids_sha256=row_hash(scored_ids),
        period_one_fit_rows=len(first),period_two_memory_rows=len(bank),history_fit_ids_sha256=row_hash(rowids[first]),
        memory_ids_sha256=row_hash(rowids[period==2]),target_ids_sha256=row_hash(rowids[period==3]),
        model_feature_space="centered ridge logits in period-one standardized coordinates",
        head_sha256=hashlib.sha256(c.astype("<f8").tobytes()+bias.astype("<f8").tobytes()).hexdigest(),
        kappa=kappa,original_correct=int(np.sum(pred==y)),original_accuracy=float(np.mean(pred==y)),
        thresholds=THRESHOLDS.tolist(),margin_cdf=cumulative.tolist(),margin_quantile_levels=[0,.1,.25,.5,.75,.9,1],
        margin_quantiles=np.quantile(margins,[0,.1,.25,.5,.75,.9,1]).tolist())
    return dict(bank=bank,plane=plane,phi=phi,truth=vecs,old_eigenvalues=vals,x=x,y=y,c=c,bias=bias,base=base,
                pred=pred,cdf=cumulative,kappa=kappa,moment=moment,summary=summary)

def choose_updates(model,data,key):
    seed,phase,fi,d,r,n,rep=key
    require(seed==20261123 and phase==3 and d==data["x"].shape[1],"Archive key")
    bank,plane,phi=data["bank"],data["plane"],data["phi"]
    indices=np.random.default_rng(key).choice(len(bank),size=n,replace=True)
    sample=bank[indices]
    vals,v=model.spectrum(sample.T@sample/n)
    est=v[:,:r]; h=data["truth"][:,:r]
    theta,_,_=model.radius(vals,r,n)
    m=min(2,r)
    target=model.rotation(plane,phi)
    best={}
    for idx,l in enumerate(model.dictionary(plane,est)):
        truth=model.exposure(h,l)
        upper,_=model.cap(est,l,theta)
        costs=dict(sharp=upper,plugin=model.exposure(est,l),full_ball=m,oracle=truth)
        ideal=np.arctan2(np.sum(model.generator(l)*target),np.sum((l@l.T)*target))
        for method,coefficient in costs.items():
            limit=np.pi if coefficient<=model.BUDGET/2 else np.arccos(np.clip(1-model.BUDGET/coefficient,-1,1))
            angle=np.clip(ideal,-limit,limit)
            w=model.rotation(l,angle)
            loss=float(np.square(w-target).sum()/2.)
            if method not in best or loss<best[method][0]-1e-14:
                best[method]=(loss,(1-np.cos(angle))*truth,(1-np.cos(angle))*coefficient,idx,w)
    return h,best

def bound_disagreement(mse,cdf):
    curve=cdf+2*mse/THRESHOLDS**2
    index=int(np.argmin(curve))
    return min(1.,float(curve[index])),float(THRESHOLDS[index])

def evaluate(data,h,w,true_dist,cert,certified):
    x,c,pred,y=data["x"],data["c"],data["pred"],data["y"]
    ident=np.eye(w.shape[0])
    residual=w-ident
    rotated=c@w
    changed_scores=x@rotated.T+data["bias"]
    changed_pred=changed_scores.argmax(axis=1)
    moves=changed_scores-data["base"]
    mse=float(np.sum(moves*moves)/len(x))
    change=float(np.mean(pred!=changed_pred))
    acc=float(np.mean(changed_pred==y))
    c_in=float(np.linalg.norm(c@h,ord=2))
    c_out=float(np.linalg.norm(c-(c@h)@h.T,ord="fro"))
    w_size=float(np.linalg.norm(residual,ord=2))
    c_size=float(np.linalg.norm(c,ord="fro"))
    kappa=data["kappa"]
    def geometric(dist):
        f=c_in*np.sqrt(2*max(0.,dist))+c_out*w_size
        energy=kappa*f*f
        bound,thr=bound_disagreement(energy,data["cdf"])
        return float(energy),bound,thr
    true_mse,actual_geom,geom_t=geometric(true_dist)
    score_bound,score_t=bound_disagreement(mse,data["cdf"])
    # Traces verify the column convention for finite-cohort second moments.
    cw=c@residual
    trace_mse=float(np.trace(cw@data["moment"]@cw.T))
    require(np.isclose(mse,trace_mse,rtol=1e-8,atol=1e-10),"Score moment identity")
    independent_dist=float(np.sum((h.T@residual)**2)/2)
    require(abs(independent_dist-true_dist)<TOL and np.linalg.det(w)>0 and
            np.linalg.norm(w.T@w-ident,ord=2)<TOL,"Rotation geometry")
    require(mse<=true_mse*(1+TOL)+TOL and change<=min(actual_geom,score_bound)+TOL,
            "Observed change exceeds true-energy cohort bounds")
    cmse,cbnd,ct=geometric(cert) if certified else (None,None,None)
    if certified:
        require(true_dist<=cert+TOL and mse<=cmse*(1+TOL)+TOL and change<=cbnd+TOL,
                "Observed change exceeds certificate")
    return dict(changed_predictions=int(np.sum(pred!=changed_pred)),cohort_size=len(x),disagreement=change,
        correct_after=int(np.sum(changed_pred==y)),accuracy_before=data["summary"]["original_accuracy"],
        accuracy_after=acc,accuracy_difference=acc-data["summary"]["original_accuracy"],
        mean_squared_logit_change=mse,head_in_op=c_in,head_out_fro=c_out,
        head_out_fro_fraction=c_out/c_size if c_size else 0.,rotation_gap_op=w_size,
        geometric_mse_true_energy=true_mse,geometric_disagreement_true_energy=actual_geom,
        geometric_true_energy_threshold=geom_t,score_based_disagreement_bound=score_bound,
        score_bound_threshold=score_t,certificate_mse=cmse,certificate_disagreement_bound=cbnd,
        certificate_threshold=ct,certificate_vacuous=(int(cbnd>=1.-1e-12) if certified else None))

def run(topic,out,mode):
    start=time.perf_counter()
    pilot=mode=="pilot"
    require(__debug__,"Assertions required")
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()),"A fresh empty slot is required")
    out_json(out/"started.json",dict(mode=mode,pilot=pilot,scientific=not pilot))
    model,primary,inputs=get_source(topic)
    source={}
    for rel in primary["inputs"]:
        name=Path(rel).parts[1]
        source[name]=make_cohort(topic/rel,name==model.DATASETS[0],pilot,model)
    cases={}
    with (topic/PRIMARY/"case_results.csv").open(encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            if row["kind"]=="real" and row["method"] in METHODS and (not pilot or int(row["rep"])<2):
                case=cases.setdefault(row["case_id"],{})
                require(row["method"] not in case,"Duplicate primary row")
                case[row["method"]]=row
    prepared=time.perf_counter()
    rows=[]
    replay_error=0.
    for case_id,ref in cases.items():
        require(set(ref)==set(METHODS),"Incomplete primary items")
        example=ref["sharp"]
        key=list(map(int,case_id.split("-")))
        case=source[example["panel"]]
        h,best=choose_updates(model,case,key)
        for method in METHODS:
            loss,dist,bound,idx,w=best[method]
            arch=ref[method]
            err=max(abs(loss-float(arch["new_loss"])),abs(dist-float(arch["old_distortion"])),abs(bound-float(arch["bound"])))
            replay_error=max(replay_error,err)
            require(err<TOL and idx==int(arch["choice"]),"Selected primary update mismatch: "+case_id+method)
            covered=bool(int(arch["subspace_covered"]))
            certified=method=="full_ball" or (method=="sharp" and covered)
            values=evaluate(case,h,w,dist,bound,certified)
            rows.append(dict(case_id=case_id,panel=example["panel"],rank=key[4],n=key[5],rep=key[6],
                fallback=int(arch["fallback"]),memory_covered=int(covered),method=method,original_choice=idx,original_new_loss=loss,
                original_old_distortion=dist,original_bound=bound,certificate_evaluated=int(certified),**values))
    case_time=time.perf_counter()-prepared
    require(len(cases)==(24 if pilot else 240) and len(rows)==4*len(cases),"Wrong coverage")
    with (out/"case_results.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    out_json(out/"cohorts.json",{n:e["summary"] for n,e in source.items()})
    elapsed=time.perf_counter()-start
    out_json(out/"run_manifest.json",dict(article="ICLR_theory",study="fixed_head_period4",status="complete",
        mode=mode,pilot=pilot,scientific=not pilot,source_release="geometry",slurm_job=os.environ.get("SLURM_JOB_ID"),
        conda=os.environ.get("CONDA_DEFAULT_ENV"),python=sys.version,executable=sys.executable,host=platform.node(),
        numpy=np.__version__,scipy=scipy.__version__,source_sha256=sha(Path(__file__)),inputs=inputs,
        score_data="cycled_period1_timing_surrogate" if pilot else "untouched_period4_finite_cohort",
        environments=len(cases),rows=len(rows),maximum_primary_replay_error=replay_error,
        files={p.name:sha(p) for p in out.iterdir() if p.is_file()},
        timing=dict(setup_seconds=prepared-start,case_seconds=case_time,elapsed_seconds=elapsed,
                    full_projection_seconds=elapsed+9*case_time if pilot else elapsed)))
    print(json.dumps(dict(mode=mode,environments=len(cases),rows=len(rows),primary_replay_error=replay_error)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topic",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--mode",required=True,choices=["pilot","full"])
    args=p.parse_args()
    run(args.topic.resolve(),args.out.resolve(),args.mode)


"""Deterministic secondary comparator on the exact case IDs of the primary experiment.

Run with one BLAS thread. The signed coordinate and axis laws, real bank and
finite search dictionary are imported from the checksum-locked original code.
For equal-rank projectors P,Q, P-Q has at most min(r,d-r) positive eigenvalues,
each at most the sine of the maximal principal angle. Ky Fan bounds the trace
on a k-plane by min(k,r,d-r) times that sine.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import scipy

BASE = Path(__file__).resolve().parent
TOPIC = BASE.parents[1]
RUN = Path("data/archived/geometry")
MODEL = Path("source/geometry/model.py")
MANIFEST_SHA = "8776be44f150372b6fdede20e5baac48595219bf177fe3adf5459c22c131b1af"
TOL = 1e-8
IMPROVEMENT = 1e-9

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def verify(path, expected):
    if sha(path)!=expected:
        raise ValueError(f"Fingerprint mismatch: {path}")

def load_source(topic):
    manifest_path = topic/RUN/"run_manifest.json"
    verify(manifest_path,MANIFEST_SHA)
    manifest=json.loads(manifest_path.read_text(encoding="utf8"))
    model_path=topic/MODEL
    verify(model_path,manifest["source_sha256"])
    verify(model_path.with_name("config.json"),manifest["config_sha256"])
    verify(topic/RUN/"case_results.csv",manifest["files"]["case_results.csv"])
    for name,expected in manifest["inputs"].items():
        verify(topic/name,expected)
    spec=importlib.util.spec_from_file_location("verified_t2",model_path)
    model=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model,manifest

def refit(model,h,plane,phi,sample):
    d,r=h.shape
    vals,basis=model.spectrum(sample.T@sample/len(sample))
    estimated=basis[:,:r]
    theta,_,_=model.radius(vals,r,len(sample))
    target=model.rotation(plane,phi)
    best={}
    for idx,candidate in enumerate(model.dictionary(plane,estimated)):
        empirical=model.exposure(estimated,candidate)
        true=model.exposure(h,candidate)
        sharp,_=model.cap(estimated,candidate,theta)
        k=candidate.shape[1]
        m=min(r,k)
        coeffs={"sharp":sharp,"plugin":empirical,
                "norm_slack":min(m,empirical+k*np.sin(theta)),
                "rank_slack":min(m,empirical+min(k,r,d-r)*np.sin(theta)),
                "oracle":true,"full_ball":float(m)}
        a=np.sum((candidate@candidate.T)*target)
        b=np.sum(model.generator(candidate)*target)
        ideal=np.arctan2(b,a)
        for name,coefficient in coeffs.items():
            if coefficient<=model.BUDGET/2:
                limit=np.pi
            else:
                limit=np.arccos(np.clip(1-model.BUDGET/coefficient,-1,1))
            angle=np.clip(ideal,-limit,limit)
            new_loss=float(np.square(model.rotation(candidate,angle)-target).sum()/2)
            if name not in best or new_loss<best[name][0]-1e-14:
                best[name]=(new_loss,(1-np.cos(angle))*true,(1-np.cos(angle))*coefficient,idx)
    return best

def run(topic,out):
    model,manifest=load_source(topic)
    cases=defaultdict(dict)
    with (topic/RUN/"case_results.csv").open(encoding="utf8",newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] in cases[row["case_id"]]: raise ValueError("Duplicate archived policy")
            cases[row["case_id"]][row["method"]]=row
    if len(cases)!=1440 or any(set(x)!=set(model.POLICIES) for x in cases.values()):
        raise ValueError("Case count/method set mismatch")
    banks={}
    for panel in model.DATASETS:
        path=topic/f"Data/{panel}/Processed/ICLR_theory/panel-v1/panel.npz"
        bank,plane,phi=model.real_bank(path,panel==model.DATASETS[0])
        _,vecs=model.spectrum(bank.T@bank/len(bank))
        banks[panel]=bank,plane,phi,vecs
    rows=[]
    max_error={m:0. for m in model.POLICIES}
    max_dist_error={m:0. for m in model.POLICIES}
    mismatches=[]
    for case_id,reference in cases.items():
        keys=list(map(int,case_id.split("-")))
        stamp,phase,fi,d,r,n,rep=keys
        row=reference["sharp"]
        name=row["panel"]
        assert (stamp,phase)==(20261123,3) and (d,r,n,rep)==tuple(int(row[z]) for z in ["d","rank","n","rep"])
        rng=np.random.default_rng(keys)
        if name in banks:
            bank,plane,phi,vecs=banks[name]
            sample=bank[rng.choice(len(bank),size=n,replace=True)]
            h=vecs[:,:r]
        else:
            assert model.FAMILIES[fi]==name
            sample,h,plane,phi,_=model.synthetic(rng,name,d,r,n)
        best=refit(model,h,plane,phi,sample)
        for method in model.POLICIES:
            err=abs(best[method][0]-float(reference[method]["new_loss"]))
            dist_err=abs(best[method][1]-float(reference[method]["old_distortion"]))
            max_error[method]=max(max_error[method],err)
            max_dist_error[method]=max(max_dist_error[method],dist_err)
            if err>TOL:
                mismatches.append(dict(case=case_id,method=method,error=err))
        loss,dist,bound,choice=best["rank_slack"]
        sharp=float(reference["sharp"]["new_loss"])
        old=float(reference["norm_slack"]["new_loss"])
        rows.append(dict(case_id=case_id,panel=name,kind=row["kind"],d=d,rank=r,n=n,rep=rep,
            fallback=int(row["fallback"]),sharp_loss=sharp,original_norm_loss=old,rank_aware_norm_loss=loss,
            rank_aware_distortion=dist,rank_aware_bound=bound,rank_aware_plane_choice=choice,
            advantage_vs_rank_aware=loss-sharp))
    print("loss reconstruction errors",max_error,flush=True)
    if mismatches:
        raise ArithmeticError(f"{len(mismatches)} archived loss mismatches; first {mismatches[:8]}")
    if any(x["rank_aware_norm_loss"]>x["original_norm_loss"]+TOL or x["advantage_vs_rank_aware"] < -TOL
           or x["rank_aware_bound"]>model.BUDGET+TOL or x["rank_aware_distortion"]>model.BUDGET+TOL
           or (x["rank"]==2 and abs(x["rank_aware_norm_loss"]-x["original_norm_loss"])>TOL) for x in rows):
        raise ArithmeticError("Objective ordering, rank-two parity or feasibility invariant failed")
    def stats(group):
        gap=np.array([x["advantage_vs_rank_aware"] for x in group])
        return dict(cases=len(group),strict_improvements=int(np.sum(gap>IMPROVEMENT)),
                    mean_loss_advantage=float(gap.mean()),max_loss_advantage=float(gap.max()))
    keys=sorted({(x["panel"],x["rank"]) for x in rows})
    panels=[dict(panel=p,rank=r,**stats([x for x in rows if x["panel"]==p and x["rank"]==r])) for p,r in keys]
    out.mkdir(parents=True,exist_ok=True)
    csv_path=out/"case_results.csv"
    with csv_path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    record=dict(description="Deterministic secondary comparator, post-primary local reanalysis",platform=platform.platform(),
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,source_release="geometry",
        primary_source_sha256=manifest["source_sha256"],primary_manifest_sha256=MANIFEST_SHA,
        raw_cases_sha256=manifest["files"]["case_results.csv"],panels_sha256=manifest["inputs"],
        script_sha256=sha(Path(__file__)),secondary_csv_sha256=sha(csv_path),checked_primary_loss_rows=5*len(rows),
        tolerance=TOL,strict_win_tolerance=IMPROVEMENT,maximum_archived_new_loss_errors=max_error,
        maximum_archived_old_distortion_errors=max_dist_error,overall=stats(rows),
        by_rank=[dict(rank=r,**stats([x for x in rows if x["rank"]==r])) for r in [1,2]],
        by_panel_and_rank=panels)
    (out/"audit.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(dict(overall=record["overall"],by_rank=record["by_rank"],panels=panels)))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topic",type=Path,default=TOPIC)
    p.add_argument("--out",type=Path,default=BASE)
    a=p.parse_args()
    run(a.topic.resolve(),a.out.resolve())


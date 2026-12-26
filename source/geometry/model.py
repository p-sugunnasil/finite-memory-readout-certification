"""Finite-sample readout retention. Python 3.10+, NumPy, SciPy. CPU only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

MODE = "full"
FAMILIES = ("dense", "axis", "mixture", "weak", "isotropic")
DATASETS = ("uci-gas-drift", "uci-beijing-air")
WIDTHS, RANKS, SIZES = (6, 12), (1, 2), (64, 256, 2048)
POLICIES = ("plugin", "norm_slack", "sharp", "oracle", "full_ball")
DELTA, BUDGET = 0.05, 0.05


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_out(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def normalize(x: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, length, out=np.zeros_like(x), where=length > 1e-14)


def frame(x: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(x, mode="reduced")
    return q * np.where(np.diag(r) < 0, -1, 1)


def spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(x)
    return vals[::-1], vecs[:, ::-1]


def radius(vals: np.ndarray, rank: int, n: int) -> tuple[float, float, float]:
    ell = np.log(2 * len(vals) / DELTA)
    e = np.sqrt(ell / (2 * n)) + 2 * ell / (3 * n)
    gap = vals[rank-1] - vals[rank]
    theta = np.pi / 2 if gap <= 2 * e else np.arcsin(e / (gap-e))
    return float(theta), float(e), float(gap)


def canonical(h: np.ndarray, plane: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aligned principal vectors, aligned plane vectors and stable angles."""
    left, sigma, right = np.linalg.svd(h.T @ plane, full_matrices=True)
    count = len(sigma)
    u = h @ left
    v = plane @ right.T[:, :count]
    sine = np.linalg.norm(v - h @ (h.T @ v), axis=0)
    angles = np.arctan2(sine, sigma)
    return u, v, angles


def cap(h: np.ndarray, plane: np.ndarray, theta: float) -> tuple[float, np.ndarray]:
    u, v, alpha = canonical(h, plane)
    upper = float(np.square(np.cos(np.maximum(0.0, alpha-theta))).sum())
    witness = u.copy()
    for i, angle in enumerate(alpha):
        if angle > 1e-11:
            normal = normalize(v[:, i] - h @ (h.T @ v[:, i]))
            shift = min(theta, angle)
            witness[:, i] = np.cos(shift)*u[:, i] + np.sin(shift)*normal
    return upper, witness


def exposure(h: np.ndarray, plane: np.ndarray) -> float:
    return float(np.square(h.T @ plane).sum())


def generator(plane: np.ndarray) -> np.ndarray:
    a, b = plane.T
    return np.outer(b, a) - np.outer(a, b)


def rotation(plane: np.ndarray, phi: float) -> np.ndarray:
    return np.eye(len(plane)) + (np.cos(phi)-1)*plane@plane.T + np.sin(phi)*generator(plane)


def proper_support(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    u, s, vt = np.linalg.svd(matrix)
    sign = np.linalg.slogdet(u @ vt)[0]
    u[:, -1] *= sign
    return float(s[:-1].sum()+sign*s[-1]), u @ vt


def known_reference(h: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Weak-duality lower bound and feasible witness upper bound, including ties."""
    d, r = h.shape
    proj = h @ h.T
    lower, upper = 0.0, float(d-np.trace(target))
    def at(lam: float) -> float:
        nonlocal lower, upper
        score, w = proper_support(target + lam*proj)
        cost = np.square(h.T @ (w-np.eye(d))).sum()/2
        loss = np.square(w-target).sum()/2
        lower = max(lower, d+lam*(r-BUDGET)-score)
        if cost <= BUDGET + 1e-12:
            upper = min(upper, float(loss))
        return float(cost)
    if at(0.) > BUDGET:
        low, high = 0., 1.
        while at(high) > BUDGET and high < 2**20:
            low, high = high, high*2
        for _ in range(24):
            mid = (low+high)/2
            if at(mid) > BUDGET:
                low = mid
            else:
                high = mid
    assert lower <= upper + 1e-7
    return lower, upper


def dictionary(plane: np.ndarray, estimated: np.ndarray) -> list[np.ndarray]:
    proj = estimated @ (estimated.T @ plane)
    choices = [plane]
    for weight in (0.5, 1.0):
        candidate = plane - weight*proj
        if np.linalg.svd(candidate, compute_uv=False)[-1] > 1e-8:
            choices.append(frame(candidate))
    return choices


def policies(h: np.ndarray, estimated: np.ndarray, theta: float, target_plane: np.ndarray,
             phi: float) -> tuple[dict[str, tuple[float, float, float, int]], float, float]:
    target = rotation(target_plane, phi)
    assert np.allclose(target.T@target, np.eye(len(target)), atol=1e-10)
    m = min(2, h.shape[1])
    best: dict[str, tuple[float, float, float, int]] = {}
    for idx, plane in enumerate(dictionary(target_plane, estimated)):
        empirical = exposure(estimated, plane)
        truth = exposure(h, plane)
        sharp, witness = cap(estimated, plane, theta)
        assert abs(sharp-exposure(witness,plane)) <= 1e-8
        assert np.allclose(witness.T@witness, np.eye(h.shape[1]), atol=1e-9)
        costs = (empirical, min(m, empirical+2*np.sin(theta)), sharp, truth, float(m))
        a = np.sum((plane@plane.T)*target)
        b = np.sum(generator(plane)*target)
        ideal = np.arctan2(b, a)
        for method, coefficient in zip(POLICIES, costs):
            limit = np.pi if coefficient <= BUDGET/2 else np.arccos(np.clip(1-BUDGET/coefficient,-1,1))
            angle = np.clip(ideal, -limit, limit)
            w = rotation(plane, angle)
            loss = float(np.square(w-target).sum()/2)
            proposal = (loss, (1-np.cos(angle))*truth, (1-np.cos(angle))*coefficient, idx)
            if method not in best or loss < best[method][0]-1e-14:
                best[method] = proposal
    lo, hi = known_reference(h,target)
    assert best["oracle"][0] >= lo-1e-7
    assert best["sharp"][0] <= best["norm_slack"][0]+1e-8
    assert best["norm_slack"][0] <= best["full_ball"][0]+1e-8
    return best, lo, hi


def synthetic(rng: np.random.Generator, family: str, d: int, r: int, n: int):
    basis = frame(rng.normal(size=(d,d)))
    mass = r/d if family=="isotropic" else r/d+0.025 if family=="weak" else 0.78
    probs = np.r_[np.full(r,mass/r), np.full(d-r,(1-mass)/(d-r))]
    draws = rng.choice([-1.,1.],size=(n,d))*np.sqrt(probs)
    if family in ("axis","mixture"):
        mask = rng.random(n) < (1. if family=="axis" else 0.35)
        axis = rng.choice(d,size=int(mask.sum()),p=probs)
        draws[mask] = np.eye(d)[axis] * rng.choice([-1.,1.],size=(len(axis),1))
    loading = rng.uniform(0.15,0.95)
    plane = basis[:,r:r+2].copy()
    for j in range(min(2,r)):
        plane[:,j] = np.sqrt(1-loading**2)*plane[:,j] + loading*basis[:,j]
    return draws@basis.T, basis[:,:r], plane, rng.uniform(.55,1.55), mass/r-(1-mass)/(d-r)


def real_bank(path: Path, gas: bool) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(path,allow_pickle=False) as data:
        x = data["X"][:, :12 if gas else 7].astype(float)
        y = data["y"].astype(int)
        period = data["period"]
        assert len(x)==len(y)==len(period) and np.isfinite(x).all()
    first, past, new = period==1, period==2, period==3
    assert first.any() and past.any() and new.any()
    avg = x[first].mean(axis=0)
    x = (x-avg)/np.maximum(x[first].std(axis=0),1e-8)
    classes = 6 if gas else 2
    eye = np.eye(classes)
    design, labels = x[first], eye[y[first]]
    intercept = labels.mean(axis=0)
    coefs = np.linalg.solve(design.T@design/len(design)+0.01*np.eye(x.shape[1]),
                            design.T@(labels-intercept)/len(design))
    xp = x[past]
    residual = xp@coefs + intercept - eye[y[past]]
    bank = normalize(xp * (residual@coefs.T))
    a,b = normalize(xp.mean(axis=0)),normalize(x[new].mean(axis=0))
    shift = np.stack([a,b],axis=1)
    if np.linalg.svd(shift,compute_uv=False)[-1] < 1e-8:
        raise ValueError("The real mean-shift plane is undefined")
    return bank, frame(shift), float(np.arccos(np.clip(a@b,-1,1)))


def measure(x: np.ndarray, h: np.ndarray, plane: np.ndarray, phi: float, gap: float, meta: dict) -> list[dict]:
    n,d = x.shape; r=h.shape[1]
    assert np.linalg.norm(x,axis=1).max() <= 1+1e-10
    values, vectors = spectrum(x.T@x/n)
    est = vectors[:,:r]
    theta,e,observed_gap=radius(values,r,n)
    suberror=float(np.linalg.norm(h-est@(est.T@h),ord=2))
    on_event = suberror <= np.sin(theta) +1e-9
    estimates,lower,upper=policies(h,est,theta,plane,phi)
    output=[]
    for method,(loss,dist,bound,idx) in estimates.items():
        if method=="sharp" and on_event:
            assert dist<=bound+1e-9
        output.append(dict(**meta,d=d,rank=r,n=n,method=method,lambda_gap=gap,observed_gap=observed_gap,
                           radius=theta,moment_radius=e,sine_error=suberror,subspace_covered=int(on_event),
                           fallback=int(theta>=np.pi/2-1e-12),old_distortion=dist,bound=bound,
                           violation=int(dist>BUDGET+1e-9),new_loss=loss,choice=idx,
                           unrestricted_lower=lower,unrestricted_upper=upper))
    return output


def checks(rng: np.random.Generator, optimizer=minimize) -> list[dict]:
    rows=[]
    for d,r in ((3,0),(3,1),(3,2),(3,3),(4,2),(5,4)):
        base=frame(rng.normal(size=(d,d))); h=base[:,:r]
        for typ,plane in (("aligned",base[:,:2]),("orthogonal_if_possible",base[:,-2:]),
                          ("oblique",frame(rng.normal(size=(d,2))))):
            for theta in (0.,0.29,np.pi/2):
                pred,wit=cap(h,plane,theta)
                assert abs(exposure(wit,plane)-pred)<1e-8
                assert r==0 or np.linalg.norm(wit-h@(h.T@wit),ord=2)<=np.sin(theta)+1e-8
                # In 3-D a line or a hyperplane is parameterized by a single unit normal.
                actual=None; accepted=0
                if d==3 and r in (1,2) and theta>0:
                    center=base[:,0] if r==1 else base[:,-1]
                    proj=plane@plane.T
                    def score(z):
                        return float(z@proj@z) if r==1 else float(2-z@proj@z)
                    cons=[dict(type="eq",fun=lambda z:z@z-1),
                          dict(type="ineq",fun=lambda z:center@z-np.cos(theta))]
                    candidates=[center]
                    for _ in range(8):
                        z=rng.normal(size=3); z=normalize(z-center*(z@center))
                        t=rng.uniform(.03,.97)*theta
                        result=optimizer(lambda v:-score(v),center*np.cos(t)+z*np.sin(t),
                                        constraints=cons,method="SLSQP",options={"ftol":1e-12,"maxiter":150})
                        if result.success and abs(result.x@result.x-1)<1e-8 and center@result.x>=np.cos(theta)-1e-8:
                            candidates.append(result.x)
                            accepted+=1
                    if accepted==0:
                        raise RuntimeError(f"No converged feasible SLSQP start: d={d}, rank={r}, alignment={typ}, theta={theta}")
                    actual=max(map(score,candidates[1:]))
                    if abs(actual-pred)>2e-6:
                        raise ArithmeticError(f"Independent cap oracle {actual} != {pred}")
                rows.append(dict(d=d,rank=r,alignment=typ,theta=theta,predicted=pred,attained=exposure(wit,plane),
                                 independent_optimum=actual, converged_starts=accepted,
                                 optimizer_status="converged" if actual is not None else "outside_oracle_design"))
    return rows


def dump_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(args) -> None:
    if not __debug__:
        raise RuntimeError("Assertions must be active for invariants")
    start=time.perf_counter()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError(f"Occupied slot {out}")
    is_test = MODE=="test"; reps = 1 if is_test else 2 if args.pilot else 20
    if is_test and args.pilot: raise ValueError("Use full candidate for the pilot")
    phase=1 if is_test else 2 if args.pilot else 3
    json_out(out/"started.json",{"phase":phase,"scientific":phase==3})
    root=args.topic.resolve(); src=Path(__file__).resolve().parent
    cfg=json.loads((src/"config.json").read_text(encoding="utf8"))
    inputs={};banks={}
    for dataset,expected in cfg["panels"].items():
        rel=f"Data/{dataset}/Processed/ICLR_theory/panel-v1/panel.npz"; path=root/rel
        if digest(path)!=expected: raise ValueError(f"Panel SHA mismatch: {rel}")
        inputs[rel]=expected; banks[dataset]=real_bank(path,dataset==DATASETS[0])
    fixed= time.perf_counter()
    dedicated=checks(np.random.default_rng(91742+phase))
    geometry=time.perf_counter()
    rows=[]
    sizes=(20,) if is_test else SIZES
    ranks=(2,) if is_test else RANKS
    widths=(6,) if is_test else WIDTHS
    for fi,family in enumerate(FAMILIES):
        for d in widths:
            for r in ranks:
                for n in sizes:
                    for rep in range(reps):
                        keys=[20261123,phase,fi,d,r,n,rep]
                        rng=np.random.default_rng(keys)
                        x,h,plane,phi,gap=synthetic(rng,family,d,r,n)
                        rows.extend(measure(x,h,plane,phi,gap,dict(panel=family,kind="synthetic",rep=rep,
                                         case_id="-".join(map(str,keys)))))
    synth_end=time.perf_counter()
    for fi,(name,(bank,plane,phi)) in enumerate(banks.items(),len(FAMILIES)):
        d=bank.shape[1]; vals,vecs=spectrum(bank.T@bank/len(bank))
        for r in ranks:
            for n in sizes:
                for rep in range(reps):
                    keys=[20261123,phase,fi,d,r,n,rep];rng=np.random.default_rng(keys)
                    ids=rng.choice(len(bank),size=n,replace=not is_test)
                    rows.extend(measure(bank[ids],vecs[:,:r],plane,phi,float(vals[r-1]-vals[r]),
                                 dict(panel=name,kind="real",rep=rep,case_id="-".join(map(str,keys)))))
    elapsed_cases=time.perf_counter()-geometry
    expected=reps*(len(FAMILIES)*len(widths)+len(banks))*len(ranks)*len(sizes)*len(POLICIES)
    assert len(rows)==expected and len({(v["case_id"],v["method"]) for v in rows})==expected
    dump_rows(out/"case_results.csv",rows);dump_rows(out/"geometry_checks.csv",dedicated)
    elapsed=time.perf_counter()-start
    files={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    json_out(out/"run_manifest.json",dict(status="complete",article="ICLR_theory",scientific=phase==3,
             mode=MODE,pilot=args.pilot,phase=phase,replicates=reps,rows=len(rows),environments=len(rows)//5,
             inputs=inputs,source_sha256=digest(Path(__file__)),config_sha256=digest(src/"config.json"),
             files=files,slurm_job=os.getenv("SLURM_JOB_ID"),conda=os.getenv("CONDA_DEFAULT_ENV"),python=sys.version,
             executable=sys.executable,host=platform.node(),numpy=np.__version__,scipy=scipy.__version__,
             timing={"setup_seconds":fixed-start,"geometry_seconds":geometry-fixed,"synthetic_seconds":synth_end-geometry,
                     "case_seconds":elapsed_cases,"elapsed_seconds":elapsed,"full_projection_seconds":
                     None if is_test else elapsed+(20/reps-1)*elapsed_cases}))
    print(json.dumps(dict(scientific=phase==3,environments=len(rows)//5,elapsed=elapsed)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--topic",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pilot",action="store_true")
    run(parser.parse_args())

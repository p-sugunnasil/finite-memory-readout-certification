"""Reproduce the SIMODS stress test. See design.md for the estimands and controls."""
from pathlib import Path
import argparse, hashlib, itertools, json, math, sys
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT/"data/archived/mnist"
sys.path.insert(0,str(ROOT/"source/mnist"))
from network import partition, pixels
from bounds import ANGLES, plane, rotation

N, M, D = 10000, 2000, 32
SEEDS = (3101,3102,3103)
SHIFTS = (-45,-25,25,45)
BUDGETS = (5,10)
EYE = np.eye(D)
def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def boundary(n,m,r,level):
    check(0<m<n and 0<=r<n-m and 0<level<1,"invalid risk parameters")
    def p(k):
        return hypergeom.cdf(k,n,r+k+1,m)
    lo,hi=-1,m
    while hi-lo>1:
        k=(hi+lo)//2
        if p(k)<=level:
            lo=k
        else:
            hi=k
    check((lo<0 or p(lo)<=level) and (hi==m or p(hi)>level),"cutoff search")
    return lo

def exhaustive():
    # Compare every calibration subset and every prefix with the one-boundary event.
    for n in range(2,10):
        for m in range(1,n):
            cal=np.array(list(itertools.combinations(range(n),m)))
            a=np.zeros((len(cal),n),dtype=int)
            a[np.arange(len(cal))[:,None],cal]=1
            x=np.cumsum(a,axis=1)
            for r,k in itertools.product(range(n-m),range(m)):
                violation=((x<=k)&(np.arange(1,n+1)-x>r)).any(axis=1)
                check(np.array_equal(violation,x[:,r+k]<=k),"prefix equivalence")
                check(abs(violation.mean()-hypergeom.cdf(k,n,r+k+1,m))<1e-12,"exact tail")
    check(boundary(10,1,0,.001)==-1,"empty acceptance set")

def load_inputs(raw):
    inventory=json.loads((ROOT/"data/sources.json").read_text(encoding="utf8"))
    digest=next(item["sha256"] for item in inventory if item["path"].endswith("mnist.npz"))
    check(hashlib.sha256(raw.read_bytes()).hexdigest()==digest,"unrecognized MNIST")
    with np.load(raw,allow_pickle=False) as a:
        images,labels,old=a["x_train"],a["y_train"],a["x_test"]
    check(images.shape==(60000,28,28) and old.shape==(N,28,28) and
          labels.shape==(60000,) and labels.dtype==np.uint8 and labels.max()==9,"raw schema")
    with np.load(ARCH/"splits.npz",allow_pickle=False) as a:
        roles={k:a[k] for k in a.files}
    for key,ids in partition(labels).items():
        check(np.array_equal(roles[key],ids),key+" role mismatch")
    perm=np.random.default_rng(829253).permutation(N)
    check(np.array_equal(roles["old_pool_cal"],perm[:M]) and
          np.array_equal(np.sort(roles["old_pool_probe"]),np.sort(perm[M:])),"old split")
    for ids in roles.values():
        check(ids.dtype.kind in "iu" and ids.min()>=0 and np.unique(ids).size==ids.size,"invalid IDs")
    return images,labels,old,roles

def params(seed):
    with np.load(ARCH/f"weights_{seed}.npz",allow_pickle=False) as a:
        w=[a[f"p{i}"] for i in range(6)]
    check([x.shape for x in w]==[(196,128),(128,D),(D,10),(128,),(D,),(10,)]
          and all(x.dtype.kind=="f" and np.isfinite(x).all() for x in w),"weights")
    c=w[2].T.astype(float)
    return w,c-c.mean(axis=0),w[5].astype(float)-float(w[5].astype(float).mean())

def encode(images,w,shift=0):
    a=np.maximum(pixels(images,shift)@w[0]+w[3],0.)
    h=np.maximum(a@w[1]+w[4],0.).astype(float)
    check(h.shape==(len(images),D) and np.isfinite(h).all(),"features")
    return h

def unit(h):
    length=np.linalg.norm(h,axis=1,keepdims=True)
    return np.divide(h,length,out=np.zeros_like(h),where=length>0)

def weights(y,digit):
    check(np.all(np.bincount(y,minlength=10)==400),"class balance")
    a=np.full(len(y),1/len(y)) if digit<0 else np.where(y==digit,.8,.2/9)/400
    check(abs(a.sum()-1)<1e-12 and a.min()>0,"class mixture")
    return a

def basis(z):
    val,vec=np.linalg.eigh(z.T@z/len(z))
    check(val[0]>=-1e-12 and val.sum()<=1+1e-12 and val[-1]>val[-2],"leading direction")
    return vec[:,-1],float(val[-1]-val[-2])

def old_scores(h,c,b):
    logits=h@c.T+b
    hi=np.partition(logits,-2,axis=1)
    den=np.sqrt(2)*np.linalg.norm(h,axis=1)
    scores=np.divide(hi[:,-1]-hi[:,-2],den,out=np.full(len(h),np.inf),where=den>0)
    check((scores>=0).all(),"margins")
    return np.sort(scores)

def data_cost(h,c,b,y,a):
    logits=h@c.T+b
    ce=logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]
    check(np.isfinite(ce).all() and ce.min()>-1e-10,"cross entropy")
    return float(a@ce),float(100*(a@(logits.argmax(axis=1)==y)))

def candidates(h,y,a,c,b,q,sine,cal,order):
    err=softmax(h@c.T+b,axis=1)
    err[np.arange(len(y)),y]-=1
    grad=(c.T@(err*a[:,None]).T)@h
    k=(grad.T-grad)/2
    residual=EYE-np.outer(q,q)
    old=(cal@c.T+b).argmax(axis=1)
    yield EYE,dict(family="identity",angle=0.,plugin=0.,rank=0.,sharp=0.,full=0.,
                   threshold=0.,k_margin=0,k_replay=0,loss=data_cost(h,c,b,y,a)[0])
    for family,skew in (("raw",k),("projected",residual@k@residual)):
        check(np.linalg.norm(skew)>1e-10,"degenerate gradient")
        l=plane(skew)
        overlap=np.clip(np.linalg.norm(q@l),0,1)
        cap=np.cos(max(0.,np.arccos(overlap)-np.arcsin(sine)))**2
        slack=min(1.,overlap**2+sine)
        check(overlap**2-1e-10<=cap<=slack+1e-10,"coefficient ordering")
        norm=np.linalg.norm(c@l,2)
        for angle in ANGLES:
            rot=rotation(l,angle)
            check(np.max(abs(rot.T@rot-EYE))<1e-11 and np.linalg.det(rot)>0,"rotation")
            scale=1-np.cos(angle)
            threshold=2*np.sin(angle/2)*norm
            km=int(np.searchsorted(order,threshold,side="right"))
            kr=int(np.count_nonzero((cal@(c@rot).T+b).argmax(axis=1)!=old))
            check(0<=kr<=km<=M,"calibration containment")
            yield rot,dict(family=family,angle=angle,plugin=scale*overlap**2,
                rank=scale*slack,sharp=scale*cap,full=scale,threshold=threshold,
                k_margin=km,k_replay=kr,loss=data_cost(h,c@rot,b,y,a)[0])

def limits():
    return {str(p):{name:boundary(N,M,(N-M)*p//100,.025/tests)
            for name,tests in (("order",6),("original",960),("replay",2112))}
            for p in BUDGETS}

def select(inputs,out):
    # No old complement or new evaluation rows enter the candidate or policy code.
    images,y,old,ids=inputs
    choices,grid,arrays,sketches=[],[],{},[]
    cut=limits()
    for seed in SEEDS:
        w,c,b=params(seed)
        cal=encode(old[ids["old_pool_cal"]],w)
        order=old_scores(cal,c,b)
        draws=np.random.default_rng([seed,73219]).choice(4000,2048,replace=True)
        sampled=unit(encode(images[ids["bank"][draws]],w))
        q,gap=basis(sampled)
        ell=np.log(2*D*3/.025)
        e=np.sqrt(ell/(2*2048))+2*ell/(3*2048)
        sine=float(e/(gap-e)) if gap>2*e else 1.
        sketches.append(dict(seed=seed,gap=gap,sine=sine,radius=e))
        arrays[f"q{seed}"]=q
        for shift in SHIFTS:
            h=encode(images[ids["adapt"]],w,shift)
            lab=y[ids["adapt"]]
            for digit in range(-1,10):
                key=dict(seed=seed,shift=shift,digit=digit)
                a=weights(lab,digit)
                trials=list(candidates(h,lab,a,c,b,q,sine,cal,order))
                check(len(trials)==17,"candidate family")
                rows=[dict(**key,idx=j,**row) for j,(_,row) in enumerate(trials)]
                arrays[f"{seed}_{shift}_{digit}"]=np.stack([rot for rot,_ in trials])
                grid.extend(rows)
                def choose(name,budget,allowed):
                    valid=[row for row in rows if row["idx"]==0 or allowed(row)]
                    best=min(valid,key=lambda x:x["loss"])
                    choices.append(dict(**key,budget=budget,policy=name,idx=best["idx"],
                                        feasible=len(valid)-1))
                choose("free",0,lambda row:True)
                for rule in ("plugin","rank","sharp","full"):
                    choose(rule,0,lambda row:row[rule]<=.05)
                for p in BUDGETS:
                    cap=cut[str(p)]
                    choose("margin",p,lambda row:row["k_margin"]<=cap["order"])
                    choose("joint",p,lambda row:row["sharp"]<=.05 and row["k_margin"]<=cap["order"])
                    choose("replay",p,lambda row:row["k_replay"]<=cap["replay"])
                    choose("scalar960",p,lambda row:row["k_margin"]<=cap["original"])
    check(len(choices)==132*13 and len(grid)==132*17,"grid counts")
    pd.DataFrame(choices).to_csv(out/"choices.csv",index=False)
    pd.DataFrame(grid).to_csv(out/"grid.csv",index=False)
    pd.DataFrame(sketches).to_csv(out/"sketches.csv",index=False)
    (out/"cutoffs.json").write_text(json.dumps(cut,indent=2)+"\n",encoding="utf8")
    return arrays

def evaluate(inputs,out,arrays):
    images,y,old,ids=inputs
    choices=pd.read_csv(out/"choices.csv")
    trials=pd.read_csv(out/"grid.csv")
    keys=["seed","shift","digit","idx"]
    frozen=choices[keys].drop_duplicates()
    evals,diagnostics=[],[]
    oldnets=json.loads((ARCH/"networks.json").read_text(encoding="utf8"))
    for seed in SEEDS:
        w,c,b=params(seed)
        bank=encode(images[ids["bank"]],w)
        u,popgap=basis(unit(bank))
        q=arrays[f"q{seed}"]
        # Retrospective oracle variance audit for the distinct rank-four study.
        errors=softmax(bank@c.T+b,axis=1)
        errors[np.arange(len(bank)),y[ids["bank"]]]-=1
        z=unit(bank*(errors@c))
        check(np.all(np.abs(np.linalg.norm(z,axis=1)-1)<1e-10),"unit sensitivity bank")
        lam=np.linalg.eigvalsh(z.T@z/len(z))
        var=float(np.max(lam*(1-lam)))
        gap=next(x["memory"]["gap"] for x in oldnets if x["seed"]==seed)
        ell=np.log(2*D*3/.025)
        n=8192
        oracle=ell/(3*n)+np.sqrt((ell/(3*n))**2+2*var*ell/n)
        minimum=math.floor(ell*(2*var+gap/3)/(gap/2)**2)+1
        diagnostics.append(dict(seed=seed,popgap=popgap,sine_error=np.linalg.norm(u-q*(q@u)),
            original_gap=gap,oracle_variance=var,oracle_radius=oracle,oracle_n=minimum))
        probe=encode(old[ids["old_pool_probe"]],w)
        base=(probe@c.T+b).argmax(axis=1)
        for shift in SHIFTS:
            h=encode(images[ids["new_probe"]],w,shift)
            lab=y[ids["new_probe"]]
            for digit in range(-1,10):
                a=weights(lab,digit)
                ce0,acc0=data_cost(h,c,b,lab,a)
                chosen=frozen.loc[(frozen.seed==seed)&(frozen["shift"]==shift)&(frozen.digit==digit),"idx"]
                for j in chosen.to_numpy():
                    rot=arrays[f"{seed}_{shift}_{digit}"][j]
                    ce,acc=data_cost(h,c@rot,b,lab,a)
                    flips=np.count_nonzero((probe@(c@rot).T+b).argmax(axis=1)!=base)
                    cost=.5*np.linalg.norm(u@(rot-EYE))**2
                    evals.append(dict(seed=seed,shift=shift,digit=digit,idx=j,
                        flips=flips,cost=cost,ce_gain=ce0-ce,acc_gain=acc-acc0))
    d=pd.DataFrame(diagnostics).merge(pd.read_csv(out/"sketches.csv"),on="seed",validate="1:1")
    d.to_csv(out/"diagnostics.csv",index=False)
    data=choices.merge(trials,on=keys,validate="m:1").merge(pd.DataFrame(evals),on=keys,validate="m:1")
    check(len(data)==len(choices) and not data.isna().any().any(),"outcome join")
    check(np.isfinite(data.select_dtypes("number").to_numpy()).all(),"finite outcomes")
    check(data.flips.between(0,N-M).all() and data.cost.between(0,2+1e-12).all(),"endpoints")
    data["group"]=np.where(data.digit<0,"balanced","skew")
    data["coeff_fail"]=data.cost>.05+1e-9
    data["over5"]=data.flips>400
    data["over10"]=data.flips>800
    data["move"]=data.idx!=0
    data["improved"]=data.ce_gain>1e-10
    data.to_csv(out/"outcomes.csv",index=False)
    s=data.groupby(["group","budget","policy"],sort=True).agg(
        tasks=("idx","size"),moves=("move","sum"),gains=("improved","sum"),
        coeff_fail=("coeff_fail","sum"),over5=("over5","sum"),over10=("over10","sum"),
        mean_ce_gain=("ce_gain","mean"),mean_pp=("acc_gain","mean"),max_flips=("flips","max"))
    check(len(s)==26 and set(s.tasks)=={12,120},"report strata")
    s.to_csv(out/"summary.csv",float_format="%.10g")
    print(d.to_string(index=False))
    print(s.to_string())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist",type=Path,default=ROOT/"Data/mnist/Origin/keras-v1/mnist.npz")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    exhaustive()
    inputs=load_inputs(args.mnist)
    args.out.mkdir(exist_ok=False,parents=True)
    arrays=select(inputs,args.out)
    evaluate(inputs,args.out,arrays)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

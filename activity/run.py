"""Reproduce the subject-separated HAR experiment. See design.md for estimands and leakage controls."""
from pathlib import Path
import argparse, hashlib, io, itertools, json, zipfile
from functools import lru_cache
from urllib.request import urlopen
import numpy as np
import pandas as pd
from scipy.special import logsumexp,softmax
from scipy.stats import hypergeom,binom
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
SOURCE="https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA="c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
PLAN="f3c2a44a763c002a7f05758e9cf5b56e7d5a52cd5249b77c87e582e104e0e208"
N,D=2286,256
MS=(256,512,1024)
JS=(16,100,1000,10000)
ALPHA=.05
def require(ok,msg):
    if not ok:
        raise ValueError(msg)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def fetch(path):
    if not path.exists():
        with urlopen(SOURCE,timeout=120) as response:
            data=response.read(70000000)
        require(hashlib.sha256(data).hexdigest()==SHA,"provider digest")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as fh:
            fh.write(data)
    require(digest(path)==SHA,"HAR digest")

def load(path):
    # Subject allocation precedes fitting. No provider-wide standardized feature table is used.
    blocks={}
    with zipfile.ZipFile(path) as outer,zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        for part,size in (("train",7352),("test",2947)):
            def array(name,kind=float):
                p="UCI HAR Dataset/"+part+"/"+name+"_"+part+".txt"
                return np.loadtxt(io.BytesIO(z.read(p)),dtype=kind)
            people=array("subject",int)
            labels=array("y",int)-1
            require(people.shape==labels.shape==(size,) and set(labels)==set(range(6)),"input roles")
            waves=np.stack([array("Inertial Signals/"+s+"_"+a)
                for s in ("total_acc","body_gyro") for a in "xyz"],axis=1)
            require(waves.shape==(size,6,128) and np.isfinite(waves).all(),"sensor windows")
            blocks[part]=people,labels,waves
    train,test=(np.unique(blocks[p][0])for p in ("train","test"))
    require(len(train)==21 and len(test)==9 and len(np.union1d(train,test))==30,"participant separation")
    roles={}
    for group,part,ids in (("learn","train",train[:12]),("bank","train",train[12:15]),
         ("old","train",train[15:]),("adapt","test",test[:4]),("target","test",test[4:])):
        people,y,signal=blocks[part]
        take=np.isin(people,ids)
        roles[group]=signal[take],y[take],people[take]
    require(sum(len(s[0]) for s in roles.values())==10299 and len(roles["old"][0])==N,"row accounting")
    require(all(not np.intersect1d(a[2],b[2]).size for a,b in itertools.combinations(roles.values(),2)),"subject overlap")
    return roles

def transform(x):
    # Window-local features, one FFT of fixed length per channel.
    amp=np.abs(np.fft.rfft(x,axis=2)[:,:,1:33])/128
    f=np.concatenate([x.mean(2,keepdims=True),x.std(2,keepdims=True),amp],axis=2).reshape(len(x),204)
    require(np.isfinite(f).all(),"feature domain")
    return f
def fit(role):
    signal,y,_=role
    x=transform(signal)
    mu=x.mean(0)
    sd=np.maximum(1.e-8,x.std(0))
    x=(x-mu)/sd
    rng=np.random.Generator(np.random.PCG64(42061))
    params=[rng.standard_normal((204,D))*np.sqrt(2/204),np.zeros(D),
            rng.standard_normal((D,6))*np.sqrt(2/D),np.zeros(6)]
    first=[np.zeros_like(p)for p in params]
    second=[np.zeros_like(p)for p in params]
    step=0
    for epoch in range(40):
        order=rng.permutation(len(x))
        for batch in range(0,len(x),128):
            ids=order[batch:batch+128]
            z=x[ids]
            u,a,v,b=params
            h=np.maximum(0.,z@u+a)
            err=softmax(h@v+b,axis=1)
            err[np.arange(len(ids)),y[ids]]-=1.
            err/=len(ids)
            back=(err@v.T)*(h>0)
            grad=(z.T@back,back.sum(0),h.T@err,err.sum(0))
            step+=1
            for p,g,m,s in zip(params,grad,first,second):
                m*=.9
                m+=.1*g
                s*=.999
                s+=.001*g*g
                p-=.001*(m/(1-.9**step))/(np.sqrt(s/(1-.999**step))+1.e-8)
    require(all(np.isfinite(p).all()for p in params),"model state")
    return dict(mu=mu,sd=sd,u=u,a=a,c=(v-v.mean(1,keepdims=True)).T,b=b-b.mean())

def encode(signal,model):
    x=(transform(signal)-model["mu"])/model["sd"]
    h=np.maximum(x@model["u"]+model["a"],0)
    require(h.shape==(len(x),D) and np.isfinite(h).all(),"hidden state")
    return h

def plane(k):
    # A skew matrix has a two-dimensional leading singular space.
    u=np.linalg.svd(k,full_matrices=False)[0][:,0]
    v=k@u
    v-=u*(v@u)
    require(np.linalg.norm(v)>1.e-10,"zero plane")
    l=np.column_stack([u,v/np.linalg.norm(v)])
    require(np.allclose(l.T@l,np.eye(2),atol=1.e-12),"plane frame")
    return l

def build_frames(bank,adapt,model):
    c,b=model["c"],model["b"]
    z=encode(bank[0],model)
    norm=np.linalg.norm(z,axis=1,keepdims=True)
    z=np.divide(z,norm,out=np.zeros_like(z),where=norm>0)
    val,vec=np.linalg.eigh(z.T@z/len(z))
    require(val[-4]-val[-5]>1.e-10 and val[0]>-1.e-10,"bank basis")
    q=vec[:,-4:]
    proj=np.eye(D)-q@q.T
    h,y,group=encode(adapt[0],model),adapt[1],adapt[2]
    frames=[]
    for person in np.unique(group):
        ix=group==person
        t=h[ix]
        err=softmax(t@c.T+b,axis=1)
        err[np.arange(len(t)),y[ix]]-=1.
        grad=(c.T@err.T)@t/len(t)
        k=(grad.T-grad)/2
        frames.extend([plane(k),plane(proj@k@proj)])
    frames=np.array(frames)
    require(frames.shape==(8,D,2),"eight planes")
    return q,frames,h

def angles():
    seq=[1/64,1/4]
    for j in range(1,4097):
        v=int(format(j,"b")[::-1],2)/2**j.bit_length()
        x=2**(-12+12*v)
        if x not in (1/64,1/4):
            seq.append(x)
        if len(seq)==1250:
            break
    require(len(set(seq))==1250 and max(seq)<=1,"dictionary angles")
    return np.array(seq)

def margins(h,c,b):
    logits=h@c.T+b
    v=np.partition(logits,-2,axis=1)
    den=np.sqrt(2)*np.linalg.norm(h,axis=1)
    q=np.divide(v[:,-1]-v[:,-2],den,out=np.full(len(h),np.inf),where=den>0)
    require(np.all(q>=0),"margin order")
    return q

def caps(q,frames,c):
    total=np.linalg.norm(c,2)
    beta=min(total,np.linalg.norm(c-(c@q)@q.T,2))
    a=np.minimum(1.,np.linalg.norm(q.T@frames,ord=2,axis=(1,2)))
    b=np.sqrt(1-a*a)
    psi=np.where(total*b<=beta,total,a*np.sqrt(max(0,total**2-beta**2))+b*beta)
    exact=np.linalg.norm(c@frames,ord=2,axis=(1,2))
    require(np.all(exact<=psi+1.e-10) and np.all(psi<=total+1.e-10),"sharp head inequality")
    return exact,psi

def candidates(q,frames,h,y,cal,c,b):
    # Only adaptation rows and the largest calibration sample. No complement predictions.
    phi=angles()
    shape=(len(phi),8)
    loss=np.empty(shape)
    flips=np.empty((*shape,len(cal)),dtype=np.bool_)
    logits=h@c.T+b
    before=cal@c.T+b
    pred=before.argmax(1)
    exact,psi=caps(q,frames,c)
    def deltas(rows,l):
        xy=rows@l
        head=c@l
        return xy@head.T,xy@np.array([[0.,1.],[-1.,0.]])@head.T
    # Bounded temporary matrices. No Python slicing over sensor records.
    for j,l in enumerate(frames):
        d,e=deltas(h,l)
        dc,ec=deltas(cal,l)
        for start in range(0,len(phi),32):
            s=slice(start,start+32)
            co=np.cos(phi[s,None,None])-1
            si=np.sin(phi[s,None,None])
            scores=logits+co*d+si*e
            loss[s,j]=(logsumexp(scores,axis=2)-scores[:,np.arange(len(y)),y]).mean(1)
            flips[s,j]=(before+co*dc+si*ec).argmax(2)!=pred
    chord=2*np.sin(phi[:,None]/2)
    ce0=float((logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]).mean())
    grid=pd.DataFrame(dict(id=np.arange(10001),plane=np.r_[-1,np.tile(np.arange(8),len(phi))],
            angle=np.r_[0.,np.repeat(phi,8)],loss=np.r_[ce0,loss.ravel()],
            exact=np.r_[0.,(chord*exact).ravel()],psi=np.r_[0.,(chord*psi).ravel()]))
    require(np.isfinite(grid.to_numpy()).all() and grid.loss.min()>=-1.e-10,"grid values")
    return grid,flips.reshape(10000,len(cal))

def tails(k,m,kind):
    r=(N-m)//20
    if kind=="hg":
        return hypergeom.cdf(k,N,r+k+1,m)
    if kind=="binomial":
        return binom.cdf(k,m,.05)
    require(kind in ("finite_hoeffding","iid_hoeffding"),"unknown tail")
    p=(r+k+1)/N if kind=="finite_hoeffding" else .05
    return np.exp(-2*m*np.maximum(p-k/m,0.)**2)

@lru_cache(None)
def boundary(m,kind,j):
    k=np.arange(m)
    ps=tails(k,m,kind)
    require(np.all(np.diff(ps)>=-1.e-10) and np.isfinite(ps).all(),"monotonicity")
    return int(np.count_nonzero(ps<=ALPHA/j)-1)

def best(mask,grid,j):
    ids=np.flatnonzero(mask)
    require(mask.shape==(j+1,) and mask[0],"identity available")
    idx=ids[np.argmin(grid.loss.to_numpy()[ids])]
    return dict(id=int(idx),feasible=len(ids)-1,maximum=float(grid.angle.to_numpy()[ids].max()))

def select(out,roles):
    require(digest(HERE/"design.md")==PLAN,"design mismatch")
    out.mkdir(exist_ok=False,parents=True)
    model=fit(roles["learn"])
    q,planes,h=build_frames(roles["bank"],roles["adapt"],model)
    np.savez(out/"state.npz",**model,q=q,planes=planes)
    c,b=model["c"],model["b"]
    perm=np.random.default_rng(42062).permutation(N)
    require(np.array_equal(np.sort(perm),np.arange(N)),"old split permutation")
    np.save(out/"permutation.npy",perm,allow_pickle=False)
    all_rows=[]
    for m in MS:
        cal=encode(roles["old"][0][perm[:m]],model)
        scores=np.sort(margins(cal,c,b))
        current,flips=candidates(q,planes,h,roles["adapt"][1],cal,c,b)
        if m==MS[0]:
            grid=current
        else:
            pd.testing.assert_frame_equal(grid[current.columns],current,check_exact=True)
        kr=np.r_[0,flips.sum(1)]
        ke=np.searchsorted(scores,grid.exact.to_numpy(),side="right")
        kp=np.searchsorted(scores,grid.psi.to_numpy(),side="right")
        ke[0]=kp[0]=0
        require(np.all(kr<=ke) and np.all(ke<=kp) and kp.max()<=m,"event containment")
        grid[f"replay{m}"],grid[f"exact{m}"],grid[f"psi{m}"]=kr,ke,kp
        rows=[]
        for j in JS:
            k=boundary(m,"hg",1)
            kb=boundary(m,"hg",j)
            order=np.argsort(grid.exact.to_numpy()[1:j+1],kind="stable")+1
            tests=tails(ke[order],m,"hg")<=ALPHA
            sequence=np.zeros(j+1,dtype=bool)
            sequence[0]=True
            sequence[order]=np.logical_and.accumulate(tests)
            require(np.array_equal(sequence[1:],ke[1:j+1]<=k),"ordered testing")
            for name,counts,cut in (("unrestricted",kr,m),("single",ke,k),("psi",kp,k),
                 ("ordered",ke,k),("bonferroni",ke,kb),("replay",kr,kb),
                 ("finite_hoeffding",ke,boundary(m,"finite_hoeffding",1)),
                 ("binomial",ke,boundary(m,"binomial",1)),
                 ("iid_hoeffding",ke,boundary(m,"iid_hoeffding",1))):
                mask=sequence.copy() if name=="ordered" else counts[:j+1]<=cut
                mask[0]=True
                picked=best(mask,grid,j)
                rows.append(dict(m=m,J=j,rule=name,cutoff=cut,**picked))
        # Cutoffs and counts for larger m cannot enter smaller-m decisions.
        pd.DataFrame(rows).to_csv(out/f"selection_{m}.csv",index=False)
        all_rows.extend(rows)
    require(len(all_rows)==108,"all declared policies")
    grid.to_csv(out/"grid.csv",index=False)
    chosen=pd.DataFrame(all_rows).merge(grid[["id","plane","angle","loss"]],on="id",validate="m:1")
    require(len(chosen)==108 and not chosen.isna().any().any(),"selection join")
    chosen.to_csv(out/"choices.csv",index=False)
    info={k:{"people":np.unique(v[2]).tolist(),"windows":len(v[0])} for k,v in roles.items()}
    (out/"roles.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print("Committed 108 policy choices before evaluation.")

def rotation_head(model,grid,idx):
    c=model["c"]
    if not idx:
        return c
    l=model["planes"][int(grid.plane.iat[idx])]
    x=grid.angle.iat[idx]
    mat=np.array([[np.cos(x),-np.sin(x)],[np.sin(x),np.cos(x)]])
    return c+((c@l)@(mat-np.eye(2)))@l.T

def assess(out,roles):
    grid=pd.read_csv(out/"grid.csv",float_precision="round_trip")
    choices=pd.read_csv(out/"choices.csv",float_precision="round_trip")
    require(len(choices)==108 and not (out/"results.csv").exists(),"selection file or existing results")
    with np.load(out/"state.npz",allow_pickle=False)as a:
        model=dict(a)
    perm=np.load(out/"permutation.npy",allow_pickle=False)
    c,b=model["c"],model["b"]
    # All primary and sensitivity decisions are frozen before evaluation.
    old=encode(roles["old"][0],model)
    scores=margins(old,c,b)
    pred=(old@c.T+b).argmax(1)
    h,y,people=encode(roles["target"][0],model),roles["target"][1],roles["target"][2]
    def metrics(head):
        logits=h@head.T+b
        return (logsumexp(logits,axis=1)-logits[np.arange(len(y)),y],
                (logits.argmax(1)==y).astype(float))
    base,correct=metrics(c)
    old_risks,transfer=[],[]
    for idx in np.unique(choices.id):
        head=rotation_head(model,grid,idx)
        change=(old@head.T+b).argmax(1)!=pred
        direct=np.linalg.norm(head-c,2)
        require(abs(direct-grid.exact.iat[idx])<1.e-10,"operator threshold")
        require(not np.any(change&(scores>direct+1.e-10)),"pointwise flip containment")
        for m in MS:
            old_risks.append(dict(id=idx,m=m,flips=int(change[perm[m:]].sum()),
                    disagreement=100*change[perm[m:]].mean()))
        ce,hit=metrics(head)
        for person in np.r_[-1,np.unique(people)]:
            take=np.ones(len(y),dtype=bool) if person==-1 else people==person
            transfer.append(dict(id=idx,person=person,n=int(take.sum()),
                accuracy=100*correct[take].mean(),gain_pp=100*(hit[take]-correct[take]).mean(),
                ce_drop=(base[take]-ce[take]).mean()))
    panel=pd.DataFrame(transfer)
    result=choices.merge(pd.DataFrame(old_risks),on=["id","m"],validate="m:1").merge(
             panel.loc[panel.person==-1],on="id",validate="m:1")
    require(len(result)==108 and np.isfinite(result.select_dtypes("number").to_numpy()).all(),"complete results")
    result["violation"]=result.flips>((N-result.m)//20)
    result.to_csv(out/"results.csv",index=False)
    panel.to_csv(out/"target.csv",index=False)
    # Repeated splits characterize conditional sensitivity, never used to tune a policy.
    rng=np.random.default_rng(42063)
    k=boundary(512,"hg",1)
    j0=(N-512)//20+k+1
    require(k>=0,"nonempty boundary required for repetition analysis")
    prefix=np.argsort(scores,kind="stable")[:j0]
    sims=[]
    for rep in range(200):
        split=rng.permutation(N)
        selected=np.zeros(N,dtype=bool)
        selected[split[:512]]=True
        cut=np.partition(scores[selected],k)[k]
        mask=grid.exact.to_numpy()<cut
        mask[0]=True
        pick=best(mask,grid,10000)
        head=rotation_head(model,grid,pick["id"])
        changes=((old@head.T+b).argmax(1)!=pred)[~selected].sum()
        cross=bool(selected[prefix].sum()<=k)
        require(changes<=(N-512)//20 or cross,"boundary implication")
        sims.append(dict(rep=rep,**pick,flips=changes,crossing=cross,violation=changes>(N-512)//20))
    pd.DataFrame(sims).to_csv(out/"repetitions.csv",index=False)
    print(result.query("m==512 and J==10000").to_string(index=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=["select","evaluate","both"],default="both")
    args=parser.parse_args()
    fetch(args.archive)
    roles=load(args.archive)
    if args.phase!="evaluate":
        select(args.out,roles)
    if args.phase!="select":
        assess(args.out,roles)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

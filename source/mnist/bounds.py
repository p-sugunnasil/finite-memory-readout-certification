"""Old risk events, finite-population confidence limits, and rotation geometry."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom
from network import array_hash, check, loss, softmax

EVENTS=("sharp","norm","spectral","pairwise","replay")
ANGLES=(1/64,1/32,1/16,1/8,1/4,1/2,3/4,1.)
N,M,RANK,SKETCH=10000,2000,4,8192
ALPHA=.025/(3*4*16*len(EVENTS))

@lru_cache(maxsize=None)
def upper_count(k,n=N,m=M,alpha=ALPHA):
    """Largest feasible K not rejected by one-sided exact hypergeometric test."""
    check(0<=k<=m<n and 0<alpha<1,"Hypergeometric domain")
    lo,hi=k,n-m+k
    while lo<hi:
        mid=(lo+hi+1)//2
        if hypergeom.logcdf(k,n,mid,m)>np.log(alpha):
            lo=mid
        else:
            hi=mid-1
    return lo

def risk_bound(k):
    return (upper_count(int(k))-k)/(N-M)

@dataclass
class Memory:
    basis: np.ndarray
    theta: float
    head_norm: float
    remainder: float
    description: dict
    population_basis: np.ndarray

def memory(h,y,c,b,seed):
    errors=softmax(h@c.T+b)
    errors[np.arange(len(y)),y]-=1.
    z=h*(errors@c)
    lengths=np.linalg.norm(z,axis=1,keepdims=True)
    z=np.divide(z,lengths,out=np.zeros_like(z),where=lengths>0)
    rng=np.random.default_rng([seed,73219])
    ids=rng.choice(len(z),size=SKETCH,replace=True)
    sample=z[ids]
    vals,vecs=np.linalg.eigh(sample.T@sample/SKETCH)
    q=vecs[:,-RANK:]
    gap=float(vals[-RANK]-vals[-RANK-1])
    ell=np.log(2*h.shape[1]/(.025/3))
    radius=np.sqrt(ell/(2*SKETCH))+2*ell/(3*SKETCH)
    theta=np.pi/2 if gap<=2*radius else np.arcsin(radius/(gap-radius))
    c_norm=float(np.linalg.norm(c,2))
    residual=float(np.linalg.norm(c-(c@q)@q.T,2))
    rho=min(c_norm,residual+c_norm*np.sin(theta))
    # The finite reference population is used only in the independent diagnostics.
    _,pop=np.linalg.eigh(z.T@z/len(z))
    pop=pop[:,-RANK:]
    sine=float(np.linalg.norm(pop-q@(q.T@pop),2))
    desc=dict(gap=gap,bernstein_radius=float(radius),theta=float(theta),fallback=bool(gap<=2*radius),
              true_sine=sine,confidence_event=bool(sine<=np.sin(theta)+1e-10),
              residual_empirical=residual,residual_bound=float(rho),C_norm=c_norm,
              draw_ids_sha256=array_hash(ids.astype("<i8")),memory_size=SKETCH)
    return Memory(q,float(theta),c_norm,float(rho),desc,pop)

def plane(k):
    u=np.linalg.svd(k)[0][:,0]
    v=k@u
    v-=u*(u@v)
    if np.linalg.norm(v)<=1e-12:
        return np.eye(len(k))[:,:2]
    l=np.column_stack((u,v/np.linalg.norm(v)))
    check(np.allclose(l.T@l,np.eye(2),atol=1e-12),"Plane orthogonality")
    return l

def rotation(l,angle):
    u,v=l.T
    return (np.eye(len(u))+(np.cos(angle)-1)*(l@l.T)
            +np.sin(angle)*(np.outer(v,u)-np.outer(u,v)))

@dataclass
class Candidate:
    name: str
    family: str
    angle: float
    plane: np.ndarray
    w: np.ndarray
    ce: float
    thresholds: dict
    geometry: dict

def proposals(h,y,c,b,mem):
    e=softmax(h@c.T+b)
    e[np.arange(len(y)),y]-=1.
    grad=(c.T@e.T)@h/len(y)
    k=-(grad-grad.T)/2.
    q=mem.basis
    sub=np.eye(len(k))-q@q.T
    result=[]
    for family,l in (("raw",plane(k)),("protected",plane(sub@k@sub))):
        if not result:
            result.append(Candidate("identity","identity",0.,l,np.eye(len(k)),loss(h@c.T+b,y),
                                    {key:0. for key in EVENTS[:3]},{}))
        sig=np.linalg.svd(q.T@l,compute_uv=False)
        a=np.arccos(np.clip(sig,0.,1.))
        sharp=float(np.sum(np.cos(np.maximum(0.,a-mem.theta))**2))
        norm=min(2.,np.sum(sig**2)+min(2,RANK,len(k)-RANK)*np.sin(mem.theta))
        for j,angle in enumerate(ANGLES):
            w=rotation(l,angle)
            g=2*np.sin(angle/2)
            def bound(cap):
                return g*min(mem.head_norm,mem.head_norm*min(1.,np.sqrt(cap))+mem.remainder)
            d=dict(sharp=bound(sharp),norm=bound(norm),spectral=g*np.linalg.norm(c@l,2))
            check(np.linalg.norm(w.T@w-np.eye(len(k)),2)<1e-10 and np.linalg.det(w)>0,"Invalid rotation")
            check(abs(d["spectral"]-np.linalg.norm(c@(w-np.eye(len(k))),2))<1e-10,"Spectral identity")
            if mem.description["confidence_event"]:
                check(d["spectral"]<=d["sharp"]+1e-9 and d["sharp"]<=d["norm"]+1e-9,"Geometric nesting")
            ge=dict(sharp_cap=sharp,norm_cap=float(norm),
                    true_exposure=float(np.linalg.norm(mem.population_basis.T@l,"fro")**2),
                    empirical_exposure=float(np.sum(sig**2)))
            result.append(Candidate(f"{family}_{j+1}",family,angle,l,w,loss(h@(c@w).T+b,y),d,ge))
    return result

def old_features(h,c,b):
    base=h@c.T+b
    label=base.argmax(axis=1)
    margin=base[np.arange(len(base)),label]-np.partition(base,-2,axis=1)[:,-2]
    length=np.linalg.norm(h,axis=1)
    scaled=np.divide(margin,np.sqrt(2.)*length,out=np.full_like(margin,np.inf),where=length>0)
    return dict(h=h,c=c,b=b,base=base,original=label,scaled=scaled,length=length)

def flags(state,p):
    h,c,b,base,j=(state[key] for key in ("h","c","b","base","original"))
    result={}
    for key,d in p.thresholds.items():
        result[key]=state["scaled"]<=d+1e-13
    projected=c@p.plane
    # Pairwise head-difference norms are computed only for ten classes.
    gaps=base[np.arange(len(h)),j,None]-base
    pair_dist=np.linalg.norm(projected[:,None,:]-projected[None,:,:],axis=2)
    rhs=(2*np.sin(p.angle/2)*np.linalg.norm(h@p.plane,axis=1))[:,None]*pair_dist[j]
    maybe=gaps<=rhs+1e-13
    maybe[np.arange(len(h)),j]=False
    result["pairwise"]=maybe.any(axis=1)&(state["length"]>0)
    pred=(h@(c@p.w).T+b).argmax(axis=1)
    result["replay"]=pred!=j
    if p.angle==0:
        check(not result["replay"].any(),"Identity changed prediction")
        result={s:np.zeros(len(h),dtype=bool) for s in EVENTS}
    # Direct spectral and pairwise flags are exact pointwise supersets.
    for s in ("spectral","pairwise"):
        check(not np.any(result["replay"] & ~result[s]),"A decision flip escaped its deterministic bound")
    return result,pred


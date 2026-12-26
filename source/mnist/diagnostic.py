"""Standalone development fixture with artificial non-scientific cases."""
import numpy as np
from scipy.stats import hypergeom
from bounds import ALPHA, EVENTS, M, N, flags, memory, old_features, proposals, risk_bound, upper_count
from network import Network, check, loss

def run():
    rng=np.random.default_rng(9987)
    x=rng.normal(size=(120,196)).astype(np.float32)
    y=rng.integers(0,10,len(x))
    net=Network(23)
    trace=net.fit(x,y,2)
    h=net.features(x);c,b=net.centered_head()
    mem=memory(h,y,c,b,32)
    cand=proposals(h,y,c,b,mem)
    state=old_features(h,c,b)
    for p in cand:
        r,pred=flags(state,p)
        independent=np.array([np.argmax(c@(p.w@row)+b) for row in h])
        check(np.array_equal(independent,pred),"Wrong rotation orientation")
        check(set(r)==set(EVENTS),"Missing event")
    for k in [0,1,30,100,1000,2000]:
        u=upper_count(k)
        check(hypergeom.cdf(k,N,u,M)>ALPHA and (u==N-M+k or hypergeom.cdf(k,N,u+1,M)<=ALPHA),
              "Tail inversion boundary")
    small_n,small_m=12,4
    worst=0.
    for ktotal in range(small_n+1):
        missed=sum(hypergeom.pmf(i,small_n,ktotal,small_m)
                   for i in range(small_m+1) if upper_count(i,small_n,small_m,.15)<ktotal)
        worst=max(worst,missed)
    check(worst<=.15+1e-12,"Finite-population coverage")
    check(len(cand)==17 and len(trace)==2,"Fixture coverage")
    # Exact central difference confirms the unprojected plane orientation at identity.
    cur=old_features(h,c,b)
    e=cur["base"].copy()
    p=cand[1]
    from bounds import rotation
    derivative=(loss(h@(c@rotation(p.plane,1e-5)).T+b,y)
                -loss(h@(c@rotation(p.plane,-1e-5)).T+b,y))/(2e-5)
    check(derivative<=1e-8,"Wrong projected gradient sign")
    print(f"fixture_candidates=17; max_exact_coverage_failure={worst:.6f}; derivative={derivative:.6f}")
if __name__=="__main__":run()


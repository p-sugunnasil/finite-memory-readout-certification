"""Two-hidden-layer MNIST classifier, fixed Adam schedule and held-out roles."""
import hashlib
import numpy as np
from scipy.ndimage import rotate
from scipy.special import logsumexp

def check(ok, message):
    if not ok:
        raise ValueError(message)

def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def partition(y):
    rng=np.random.default_rng(731749)
    names=("train","bank","adapt","new_probe","pilot_pool")
    limits=(0,3000,3400,3800,4200,5200)
    groups={name:[] for name in names}
    for digit in range(10):
        indices=rng.permutation(np.flatnonzero(y==digit))
        check(len(indices)>=limits[-1],"Source class too small")
        for j,name in enumerate(names):
            groups[name].append(indices[limits[j]:limits[j+1]])
    result={name:np.concatenate(chunks) for name,chunks in groups.items()}
    all_ids=np.concatenate(list(result.values()))
    check(len(set(all_ids))==len(all_ids)==52000,"Overlapping rows")
    return result

def pixels(images, angle=0):
    check(images.ndim==3 and images.shape[1:]==(28,28) and images.dtype==np.uint8,"MNIST images")
    if angle:
        images=rotate(images.astype(np.float32),angle,axes=(2,1),reshape=False,order=1,
                      mode="constant",cval=0.,prefilter=False)
    pooled=images.reshape(len(images),14,2,14,2).mean(axis=(2,4),dtype=np.float32)
    return np.ascontiguousarray(pooled.reshape(len(images),196)/np.float32(255.))

def softmax(logits):
    exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True)

def loss(logits,y):
    return float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]))

class Network:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        dims=(196,128,32,10)
        self.weights=[(self.rng.standard_normal((a,b))*np.sqrt(2./a)).astype(np.float32)
                      for a,b in zip(dims[:-1],dims[1:])]
        self.biases=[np.zeros(width,np.float32) for width in dims[1:]]
        self.params=self.weights+self.biases
        self.first=[np.zeros_like(w) for w in self.params]
        self.second=[np.zeros_like(w) for w in self.params]
        self.updates=0

    def hidden(self,x):
        first=np.maximum(x@self.weights[0]+self.biases[0],0.)
        second=np.maximum(first@self.weights[1]+self.biases[1],0.)
        return first,second

    def features(self,x):
        return self.hidden(x)[1].astype(float)

    def centered_head(self):
        c=self.weights[2].T.astype(float)
        b=self.biases[2].astype(float)
        return c-c.mean(axis=0), b-b.mean()

    def step(self,x,y):
        h1,h2=self.hidden(x)
        logits=h2@self.weights[2]+self.biases[2]
        ce=loss(logits,y)
        dy=softmax(logits)
        dy[np.arange(len(y)),y]-=1
        dy/=len(y)
        dh2=(dy@self.weights[2].T)*(h2>0.)
        dh1=(dh2@self.weights[1].T)*(h1>0.)
        gradients=[x.T@dh1,h1.T@dh2,h2.T@dy,dh1.sum(axis=0),dh2.sum(axis=0),dy.sum(axis=0)]
        self.updates+=1
        for p,a,b,g in zip(self.params,self.first,self.second,gradients):
            a*=.9; a+=.1*g
            b*=.999; b+=.001*g*g
            p-=.001*(a/(1.-.9**self.updates))/(np.sqrt(b/(1.-.999**self.updates))+1e-8)
        return ce

    def fit(self,x,y,epochs):
        trace=[]
        for epoch in range(epochs):
            ids=self.rng.permutation(len(x))
            total=0.
            for start in range(0,len(ids),256):
                batch=ids[start:start+256]
                total+=len(batch)*self.step(x[batch],y[batch])
            check(np.isfinite(total) and all(np.isfinite(w).all() for w in self.params),"Nonfinite training")
            trace.append(dict(epoch=epoch+1,mean_preupdate_batch_ce=total/len(x),updates=self.updates))
        return trace


"""Disjoint matching and Gaussian moment reduction, on CPU."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from .gaussian import MASS


def moments(g):
    r = Rotation.from_quat(g[:,[7,8,9,6]]).as_matrix()
    a = r*g[:,None,3:6]
    return MASS*g[:,3:6].prod(1)*g[:,10],g[:,:3],a@a.transpose(0,2,1)


def combine(m,p,c,i,j):
    total = m[i]+m[j]
    w = (m[i]/total)[:,None]
    delta = p[i]-p[j]
    mean = p[j]+w*delta
    cov = c[j]+w[:,:,None]*(c[i]-c[j])+(w*(1-w))[:,:,None]*delta[:,:,None]*delta[:,None,:]
    return total,mean,cov


def encode(m,p,c):
    val,r = np.linalg.eigh(c)
    r[:,:,0] *= np.linalg.det(r)[:,None]
    q = Rotation.from_matrix(r).as_quat()[:,[3,0,1,2]]
    q[q[:,0]<0]*=-1
    s = np.sqrt(val.clip(1e-12))
    return np.column_stack((p,s,q,m/(MASS*s.prod(1))))


def cost(g,m,p,c,i,j,method):
    dist = np.linalg.norm(p[i]-p[j],axis=1)
    if method=="nearest":
        return dist
    size = (g[i,3:6].mean(1)+g[j,3:6].mean(1))
    score = dist/size + np.abs(np.log(g[i,10]/g[j,10])) + np.linalg.norm(c[i]-c[j],axis=(1,2))/size**2
    if method=="field":
        # Approximate integrated L1 on 5^3 local midpoints for each candidate.
        a,b,d = combine(m,p,c,i,j)
        grid = np.indices((5,5,5)).reshape(3,-1).T/5-0.4
        width = np.maximum(6*np.sqrt(np.diagonal(d,axis1=1,axis2=2)),size[:,None])
        pts = b[:,None]+grid*width[:,None]
        def sample(mass,center,cov):
            diff = pts-center[:,None]
            power = ((diff@np.linalg.inv(cov))*diff).sum(-1)
            return (mass/(MASS*np.sqrt(np.linalg.det(cov))))[:,None]*np.exp(-0.5*power)
        err = sample(m[i],p[i],c[i])+sample(m[j],p[j],c[j])-sample(a,b,d)
        score += np.abs(err).mean(1)*width.prod(1)/a
    return score


def merge(g,method,k):
    g = g.astype(np.float64)
    m,p,c = moments(g)
    keep = np.ones(len(g),bool)
    pairs = []
    while keep.any():
        ids = np.flatnonzero(keep)
        hops = min(k+1,len(ids))
        near = cKDTree(p[ids]).query(p[ids],k=hops)[1]
        i,j = np.repeat(ids,hops),ids[near.ravel()]
        valid = i!=j
        i,j = i[valid],j[valid]
        scores = np.concatenate([cost(g,m,p,c,i[t:t+2048],j[t:t+2048],method)
                                 for t in range(0,len(i),2048)])
        for pos in scores.argsort():
            x,y = i[pos],j[pos]
            if keep[x] and keep[y]:
                pairs.append((x,y))
                keep[x]=keep[y]=False
    pairs = np.array(pairs)
    parent = encode(*combine(m,p,c,*pairs.T))
    return parent.astype(np.float32),pairs


def groups(fine,args):
    g = fine
    ids = np.arange(len(g))[:,None]
    data = dict(fine=fine)
    for level in range(1,args.levels+1):
        g,pairs = merge(g,args.merge,args.neighbors)
        ids = ids[pairs].reshape(len(g),-1)
        data[f"level{level}"] = g
        data[f"pairs{level}"] = pairs
    if not np.array_equal(np.sort(ids.ravel()),np.arange(len(fine))):
        raise ValueError("invalid partition")
    return dict(data,children=ids)


def neighbors(g,k):
    if k>=len(g):
        raise ValueError("K must be smaller than number of parents")
    ids = np.arange(len(g))[:,None]
    if not k:
        return ids
    near = cKDTree(g[:,:3]).query(g[:,:3],k=k+1)[1]
    # Exclude self even for duplicate coordinates.
    valid = near!=ids
    return np.hstack((ids,near[valid & (valid.cumsum(1)<=k)].reshape(len(g),k)))


def subsample(g,count,method,seed):
    rng = np.random.default_rng(seed)
    if method=="random":
        indices = rng.choice(len(g),count,replace=False)
    else:
        # Exact FPS baseline, O(N * count), intended for small ablations.
        indices = []
        dist = np.full(len(g),np.inf)
        j = rng.integers(len(g))
        for _ in range(count):
            indices.append(j)
            np.minimum(dist,cdist(g[:,:3],g[j:j+1,:3])[:,0],out=dist)
            dist[indices] = -1
            j = np.argmax(dist)
    out = g[indices].copy()
    out[:,10] *= moments(g)[0].sum()/moments(out)[0].sum()
    return out


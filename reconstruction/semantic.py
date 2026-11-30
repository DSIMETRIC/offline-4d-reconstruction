"""Semantic surface projection and conservative multi-view evidence aggregation."""
from dataclasses import dataclass
import numpy as np
from .uncertainty import backproject

@dataclass
class SemanticFrame:
    depth: np.ndarray
    labels: np.ndarray
    K: np.ndarray
    T_world_camera: np.ndarray
    pose_cov: np.ndarray | None = None

def project(frame, classes, stride=2, pixel_sigma=.5, depth_sigma=.03):
    d=np.asarray(frame.depth,float);labels=np.asarray(frame.labels)
    if d.ndim!=2 or labels.shape!=d.shape or not np.issubdtype(labels.dtype,np.integer) or stride<1: raise ValueError("Invalid semantic view")
    v,u=np.mgrid[0:d.shape[0]:stride,0:d.shape[1]:stride]
    z=d[v,u];l=labels[v,u]
    valid=np.isfinite(z)&(z>0)&(l>=0)&(l<classes)
    p,c=backproject(u[valid],v[valid],z[valid],frame.K,frame.T_world_camera,pixel_sigma,depth_sigma,frame.pose_cov)
    return p,l[valid],c

class SemanticMap:
    """One vote per class per voxel per view, normalized to one total vote per view.
    Keep the largest single-observation positional variance as a conservative proxy.
    No independence of observations or probabilistic calibration is claimed.
    """
    def __init__(self,classes,voxel=.1):
        if classes<2 or not np.isfinite(voxel) or voxel<=0: raise ValueError("Invalid map configuration")
        self.classes=classes;self.voxel=voxel;self.cells={}
    def integrate(self,points,labels,cov):
        p,l,c=map(np.asarray,(points,labels,cov))
        if p.shape!=(len(l),3) or l.ndim!=1 or not np.issubdtype(l.dtype,np.integer) or c.shape!=(len(l),3,3) or not np.isfinite(p).all() or not np.isfinite(c).all() or np.any(l<0) or np.any(l>=self.classes): raise ValueError("Invalid observations")
        if not len(l): return
        if not np.allclose(c,c.transpose(0,2,1),atol=1e-10): raise ValueError("Asymmetric covariance")
        eig=np.linalg.eigvalsh(c)
        if eig.min()<-1e-10: raise ValueError("Invalid covariance")
        keys,inv=np.unique(np.floor(p/self.voxel).astype(np.int64),axis=0,return_inverse=True)
        for i,k in enumerate(keys):
            mask=inv==i
            vote=np.bincount(l[mask],minlength=self.classes).astype(float);vote/=vote.sum()
            center=p[mask].mean(0);variance=float(eig[mask,-1].max())
            key=tuple(k)
            if key not in self.cells: self.cells[key]=[np.zeros(self.classes),np.zeros(3),0,0.]
            cell=self.cells[key];cell[0]+=vote;cell[1]+=center;cell[2]+=1;cell[3]=max(cell[3],variance)
    def export(self):
        points=[];labels=[];agreement=[];views=[];sigma=[];entropy=[]
        for key in sorted(self.cells):
            votes,total,n,var=self.cells[key];p=votes/n
            points.append(total/n);labels.append(int(p.argmax()));agreement.append(float(p.max()));views.append(n);sigma.append(np.sqrt(var));nz=p[p>0];entropy.append(float(-np.sum(nz*np.log(nz))))
        return {"points":np.asarray(points,float).reshape(-1,3),"labels":np.asarray(labels,int),"agreement":np.asarray(agreement,float),"views":np.asarray(views,int),"sigma_proxy_m":np.asarray(sigma,float),"entropy_nats":np.asarray(entropy,float)}

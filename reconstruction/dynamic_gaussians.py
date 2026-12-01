"""Rigid object-centric Gaussian scene. Poses map object to world.
Quaternions in exported Gaussian models are wxyz (gsplat convention).
No extrapolation or interpolation across gaps larger than max_gap.
"""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .calibration import Calibration
from .geometry import apply

class Trajectory:
    def __init__(self,times,poses,max_gap):
        self.times=np.asarray(times,float);self.poses=np.asarray(poses,float)
        if self.times.ndim!=1 or not len(self.times) or self.poses.shape!=(len(self.times),4,4) or not np.isfinite(self.times).all() or np.any(np.diff(self.times)<=0) or not np.isfinite(max_gap) or max_gap<=0:
            raise ValueError("Invalid actor trajectory")
        for T in self.poses: Calibration(T)
        self.max_gap=max_gap
    def at(self,t):
        if not np.isfinite(t): raise ValueError("Invalid query time")
        i=np.searchsorted(self.times,t)
        if i<len(self.times) and self.times[i]==t: return self.poses[i].copy()
        if i==0 or i==len(self.times) or self.times[i]-self.times[i-1]>self.max_gap: return None
        a,b=self.times[i-1:i+1];f=(t-a)/(b-a)
        T=np.eye(4);T[:3,3]=(1-f)*self.poses[i-1,:3,3]+f*self.poses[i,:3,3]
        T[:3,:3]=Slerp([a,b],Rotation.from_matrix(self.poses[i-1:i+1,:3,:3]))(t).as_matrix()
        return T

def validate_model(model):
    out={k:np.asarray(model[k],float) for k in ("means","scales","quaternions","opacity","colors")}
    n=len(out["means"])
    for k,s in {"means":(n,3),"scales":(n,3),"quaternions":(n,4),"opacity":(n,),"colors":(n,3)}.items():
        if out[k].shape!=s or not np.isfinite(out[k]).all(): raise ValueError("Invalid Gaussian "+k)
    if np.any(out["scales"]<=0) or np.any(np.abs(np.linalg.norm(out["quaternions"],axis=1)-1)>1e-4) or np.any((out["opacity"]<0)|(out["opacity"]>1)) or np.any((out["colors"]<0)|(out["colors"]>1)): raise ValueError("Invalid Gaussian parameters")
    return out

def transform(model,T):
    m=validate_model(model);Calibration(T)
    m["means"]=apply(T,m["means"])
    if len(m["means"]):
        q=m["quaternions"][:,[1,2,3,0]]
        m["quaternions"]=(Rotation.from_matrix(T[:3,:3])*Rotation.from_quat(q)).as_quat()[:,[3,0,1,2]]
    return m

def compose(static,actors,t):
    """actors: {integer ID: (local_model, Trajectory)}; static ID is -1."""
    parts=[validate_model(static)];ids=[np.full(len(parts[0]["means"]),-1,int)]
    for key,(model,traj) in sorted(actors.items()):
        if not isinstance(key,(int,np.integer)) or key<0: raise ValueError("Invalid actor ID")
        T=traj.at(t)
        if T is not None:
            m=transform(model,T);parts.append(m);ids.append(np.full(len(m["means"]),key,int))
    out={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["actor_ids"]=np.concatenate(ids)
    return out

def initialize_model(points,voxel=.1,color=(.5,.5,.5)):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all() or not np.isfinite(voxel) or voxel<=0: raise ValueError("Invalid initialization points")
    _,idx=np.unique(np.floor(p/voxel).astype(np.int64),axis=0,return_index=True)
    p=p[np.sort(idx)];n=len(p)
    return validate_model(dict(means=p,scales=np.full((n,3),voxel*.5),quaternions=np.tile([1.,0,0,0],(n,1)),opacity=np.full(n,.5),colors=np.tile(color,(n,1))))

def actors_from_tracks(tracks,frame_times,train_frames,voxel=.1,max_gap=.25):
    """Legacy centroid tracker provides translation only, not object orientation.
    Only training-frame object points contribute to local geometry.
    All supplied track poses may be used for conditioning evaluation.
    """
    t=np.asarray(frame_times,float);train=set(train_frames)
    if t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0): raise ValueError("Invalid frame times")
    actors={}
    for key,history in tracks.items():
        frames=[h["frame"] for h in history]
        if not frames or any(not isinstance(i,int) or not 0<=i<len(t) for i in frames): raise ValueError("Invalid track frames")
        points=[np.asarray(h["object_points"],float) for h in history if h["frame"] in train]
        if not points: continue
        poses=np.repeat(np.eye(4)[None],len(frames),axis=0)
        poses[:,:3,3]=[h["center"] for h in history]
        actors[int(key)]=(initialize_model(np.concatenate(points),voxel),Trajectory(t[frames],poses,max_gap))
    return actors

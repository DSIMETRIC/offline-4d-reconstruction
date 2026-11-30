"""Metric camera poses and LiDAR initialization without structure-from-motion."""
import numpy as np
from scipy.spatial import cKDTree
from .geometry import apply
from .calibration import Calibration

def camera_poses(body_poses, extrinsics, body_indices, camera_indices):
    B,E=np.asarray(body_poses,float),np.asarray(extrinsics,float)
    i,j=np.asarray(body_indices),np.asarray(camera_indices)
    if B.ndim!=3 or E.ndim!=3 or B.shape[1:]!=(4,4) or E.shape[1:]!=(4,4) or i.ndim!=1 or j.shape!=i.shape or not np.issubdtype(i.dtype,np.integer) or not np.issubdtype(j.dtype,np.integer) or np.any(i<0) or np.any(j<0) or np.any(i>=len(B)) or np.any(j>=len(E)):
        raise ValueError("Invalid pose association")
    for T in np.concatenate([B,E]): Calibration(T)
    return B[i]@E[j]

def lidar_depth(points,K,T_world_camera,height,width):
    """Nearest optical-axis depth per pixel; zero means unobserved."""
    p=apply(np.linalg.inv(T_world_camera),np.asarray(points,float))
    p=p[np.isfinite(p).all(axis=1)&(p[:,2]>1e-6)]
    q=p@K.T
    uv=np.rint(q[:,:2]/q[:,2,None]).astype(int)
    valid=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    uv,z=uv[valid],p[valid,2]
    depth=np.full(height*width,np.inf)
    np.minimum.at(depth,uv[:,1]*width+uv[:,0],z)
    depth[~np.isfinite(depth)]=0
    return depth.reshape(height,width)

def initialize(points,images,K,poses,voxel=.1):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all() or voxel<=0: raise ValueError("Invalid LiDAR geometry")
    _,idx=np.unique(np.floor(points/voxel).astype(np.int64),axis=0,return_index=True)
    p=points[np.sort(idx)]
    colors=np.zeros_like(p);count=np.zeros(len(p))
    for rgb,k,T in zip(images,K,poses):
        h,w=rgb.shape[:2];depth=lidar_depth(points,k,T,h,w)
        c=apply(np.linalg.inv(T),p);q=c@k.T
        ids=np.flatnonzero(c[:,2]>1e-6)
        uv=np.rint(q[ids,:2]/q[ids,2,None]).astype(int)
        good=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        ids,uv=ids[good],uv[good]
        good=np.abs(depth[uv[:,1],uv[:,0]]-c[ids,2])<voxel
        ids,uv=ids[good],uv[good]
        colors[ids]+=rgb[uv[:,1],uv[:,0]];count[ids]+=1
    colors=np.divide(colors,count[:,None],out=np.full_like(colors,.5),where=count[:,None]>0)
    d=cKDTree(p).query(p,k=2)[0][:,1] if len(p)>1 else np.full(1,voxel)
    scales=np.repeat(np.clip(d*.5,voxel*.2,voxel*2)[:,None],3,axis=1)
    return p,colors,scales

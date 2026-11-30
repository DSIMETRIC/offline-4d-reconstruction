"""Bounded dense CPU projective TSDF; depth is optical-axis z in meters."""
import numpy as np

class TSDF:
    def __init__(self,origin,shape,voxel=.05,truncation=.15):
        if len(shape)!=3 or any(n<1 for n in shape) or np.prod(shape)>5_000_000 or voxel<=0 or truncation<voxel: raise ValueError("Invalid volume")
        self.origin=np.asarray(origin,float);self.voxel=voxel;self.truncation=truncation
        self.values=np.ones(shape,np.float32);self.weights=np.zeros(shape,np.float32)
        self.centers=self.origin+(np.indices(shape).reshape(3,-1).T+.5)*voxel
    def integrate(self,depth,K,T_world_camera):
        depth=np.asarray(depth,float);K=np.asarray(K,float)
        if depth.ndim!=2 or K.shape!=(3,3) or K[0,0]<=0 or K[1,1]<=0: raise ValueError("Invalid camera")
        T=np.linalg.inv(T_world_camera)
        p=self.centers@T[:3,:3].T+T[:3,3];z=p[:,2]
        ids=np.flatnonzero(z>1e-6);q=p[ids]@K.T
        u=np.rint(q[:,0]/q[:,2]).astype(int);v=np.rint(q[:,1]/q[:,2]).astype(int)
        good=(u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0])
        ids,u,v=ids[good],u[good],v[good]
        observed=depth[v,u];sdf=observed-z[ids]
        good=np.isfinite(observed)&(observed>0)&(sdf>=-self.truncation)
        ids=ids[good];sdf=np.minimum(1,sdf[good]/self.truncation)
        w=self.weights.ravel();f=self.values.ravel()
        f[ids]=(f[ids]*w[ids]+sdf)/(w[ids]+1);w[ids]+=1
    def surface_points(self,threshold=.2):
        mask=(self.weights.ravel()>0)&(np.abs(self.values.ravel())<=threshold)
        return self.centers[mask]

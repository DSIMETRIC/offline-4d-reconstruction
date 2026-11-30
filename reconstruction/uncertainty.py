"""First-order uncertainty for calibrated RGB-D backprojection.

Pose covariance convention: left world-frame perturbation [translation, rotation].
Intrinsics are treated as fixed. Independent depth and pixel noise are assumed.
"""
import numpy as np
from scipy.stats import chi2

def covariance_matrix(value, n):
    C=np.asarray(value,float)
    if C.shape!=(n,n) or not np.isfinite(C).all() or not np.allclose(C,C.T,atol=1e-10) or np.linalg.eigvalsh(C).min() < -1e-10:
        raise ValueError("Invalid covariance")
    return C

def skew(p):
    x,y,z=p
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

def backproject(u,v,z,K,T,pixel_sigma=.5,depth_sigma=.03,pose_cov=None):
    K=np.asarray(K,float);T=np.asarray(T,float)
    u,v,z=map(lambda x:np.asarray(x,float),(u,v,z))
    if u.ndim!=1 or u.shape!=v.shape or u.shape!=z.shape or not np.isfinite(np.r_[u,v,z]).all() or np.any(z<=0):
        raise ValueError("Invalid depth observations")
    if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]) or abs(K[0,1])>1e-10 or abs(K[1,0])>1e-10:
        raise ValueError("Expected standard zero-skew pinhole intrinsics")
    if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(T[:3,:3]),1):
        raise ValueError("Invalid rigid camera pose")
    if not np.isfinite([pixel_sigma,depth_sigma]).all() or min(pixel_sigma,depth_sigma)<=0: raise ValueError("Invalid noise")
    C=None if pose_cov is None else covariance_matrix(pose_cov,6)
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    x,y=(u-cx)/fx,(v-cy)/fy
    local=np.column_stack([x*z,y*z,z])
    R=T[:3,:3];world=local@R.T+T[:3,3]
    J=np.zeros((len(z),3,3))
    J[:,0,0]=z/fx;J[:,1,1]=z/fy
    J[:,:,2]=np.column_stack([x,y,np.ones(len(z))])
    J=R@J
    cov=J@np.diag([pixel_sigma**2,pixel_sigma**2,depth_sigma**2])@J.transpose(0,2,1)
    if C is not None:
        P=np.stack([np.column_stack([np.eye(3),-skew(p)]) for p in world]) if len(world) else np.empty((0,3,6))
        cov+=P@C@P.transpose(0,2,1)
    return world,cov

def empirical_coverage(errors,covariances,level=.95):
    e=np.asarray(errors,float);C=np.asarray(covariances,float)
    if e.ndim!=2 or e.shape[1]!=3 or C.shape!=(len(e),3,3) or len(e)==0 or not 0<level<1 or not np.isfinite(e).all(): raise ValueError("Invalid evaluation input")
    for c in C: covariance_matrix(c,3)
    if np.any(np.linalg.eigvalsh(C)<=0): raise ValueError("Coverage requires nonsingular covariance")
    squared=np.einsum("ni,ni->n",e,np.linalg.solve(C,e[...,None])[...,0])
    return {"nominal":level,"empirical":float(np.mean(squared<=chi2.ppf(level,3))),"count":len(e),"mean_nees":float(squared.mean())}

"""Matched 3D radar/LiDAR targets; 2D radar needs a different measurement model."""
import numpy as np
from scipy.optimize import least_squares
from .geometry import pose,vector,apply,fit

def calibrate(radar,lidar,sigma=.05):
    a,b=np.asarray(radar,float),np.asarray(lidar,float)
    if a.ndim!=2 or a.shape[1]!=3 or a.shape!=b.shape or len(a)<4 or not np.isfinite(a).all() or not np.isfinite(b).all() or sigma<=0: raise ValueError("Invalid matched targets")
    initial=vector(fit(a,b))
    result=least_squares(lambda x:((apply(pose(x),a)-b)/sigma).ravel(),initial,loss="soft_l1")
    if not result.success: raise RuntimeError(result.message)
    s=np.linalg.svd(result.jac,compute_uv=False)
    rank=int(np.linalg.matrix_rank(result.jac))
    if rank<6: raise ValueError("Extrinsics unobservable")
    return pose(result.x),{"rank":rank,"condition":float(s[0]/s[-1]),"rmse_m":float(np.sqrt(np.mean(np.sum((apply(pose(result.x),a)-b)**2,axis=1))))}

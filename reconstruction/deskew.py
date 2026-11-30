"""Interpolate calibrated LiDAR poses; return points in reference sensor frame."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .geometry import apply

def deskew(points,point_times,pose_times,poses,reference_time):
    t=np.asarray(pose_times,float);q=np.asarray(point_times,float);P=np.asarray(poses,float)
    if len(t)<2 or np.any(np.diff(t)<=0) or P.shape!=(len(t),4,4) or q.shape!=(len(points),) or np.any(q<t[0]) or np.any(q>t[-1]) or not t[0]<=reference_time<=t[-1]: raise ValueError("Invalid deskew time range")
    slerp=Slerp(t,Rotation.from_matrix(P[:,:3,:3]))
    def interp(x):
        return slerp(x).as_matrix(),np.stack([np.interp(x,t,P[:,j,3]) for j in range(3)],axis=-1)
    R,p=interp(q);R0,p0=interp(reference_time)
    world=np.einsum("nij,nj->ni",R,points)+p
    return (world-p0)@R0

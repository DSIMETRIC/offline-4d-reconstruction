"""Pinhole projection; camera poses map camera to world."""
import numpy as np
from .geometry import apply

def project(world_points,K,T_world_camera):
    p=apply(np.linalg.inv(T_world_camera),np.asarray(world_points))
    if np.any(p[:,2]<=1e-6): raise ValueError("Landmark behind camera")
    q=p@np.asarray(K).T
    return q[:,:2]/q[:,2,None]

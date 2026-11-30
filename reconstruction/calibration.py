"""Calibrated sensor-frame contracts and portable NPZ ingestion."""
from dataclasses import dataclass
import numpy as np
from .geometry import apply, fit

@dataclass
class Calibration:
    T_body_lidar: np.ndarray
    clock_offset_s: float = 0.
    def __post_init__(self):
        T = np.asarray(self.T_body_lidar, float)
        if T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(T[:3,:3]),1):
            raise ValueError("Invalid rigid extrinsic")
        if not np.isfinite(self.clock_offset_s): raise ValueError("Invalid clock offset")
        self.T_body_lidar = T
    def points(self, p):
        return apply(self.T_body_lidar,p)
    def timestamps(self,t):
        return np.asarray(t)+self.clock_offset_s

def calibrate_correspondences(lidar, body):
    """Estimate extrinsic from known matched calibration target points."""
    return Calibration(fit(lidar,body))

def load_sequence(path, calibration):
    """NPZ arrays: points [N,3], offsets [F+1], timestamps [F]. No pickle."""
    with np.load(path,allow_pickle=False) as data:
        p,o,t=data["points"],data["offsets"],data["timestamps"]
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or o.ndim!=1 or not np.issubdtype(o.dtype,np.integer) or t.ndim!=1 or len(t)==0 or not np.isfinite(t).all() or len(o)!=len(t)+1 or o[0]!=0 or o[-1]!=len(p) or np.any(np.diff(o)<1) or np.any(np.diff(t)<=0):
        raise ValueError("Invalid sequence")
    return [(float(s), calibration.points(p[a:b])) for s,a,b in zip(calibration.timestamps(t),o[:-1],o[1:])]

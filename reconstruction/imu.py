"""Nominal IMU preintegration with fixed biases; no covariance/bias Jacobians."""
import numpy as np
from scipy.spatial.transform import Rotation

def preintegrate(t,accel,gyro,bias_a=None,bias_g=None):
    t,a,w=map(lambda x:np.asarray(x,float),(t,accel,gyro))
    if t.ndim!=1 or len(t)<2 or a.shape!=(len(t),3) or w.shape!=a.shape or not np.isfinite(np.r_[t,a.ravel(),w.ravel()]).all() or np.any(np.diff(t)<=0): raise ValueError("Invalid IMU samples")
    ba=np.zeros(3) if bias_a is None else np.asarray(bias_a)
    bg=np.zeros(3) if bias_g is None else np.asarray(bias_g)
    R=np.eye(3);v=np.zeros(3);p=np.zeros(3)
    for i,dt in enumerate(np.diff(t)):
        specific=R@(a[i]-ba)
        p+=v*dt+.5*specific*dt**2;v+=specific*dt
        R=R@Rotation.from_rotvec((w[i]-bg)*dt).as_matrix()
    return R,v,p,float(t[-1]-t[0])

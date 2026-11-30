"""Radar Doppler: positive range rate means receding. Static returns assumed."""
import numpy as np
from scipy.optimize import least_squares

def directions(azimuth,elevation):
    a,e=np.broadcast_arrays(azimuth,elevation)
    return np.stack([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)],axis=-1)

def predict_doppler(unit_radar, velocity_body, omega_body, T_body_radar):
    # Sensor velocity includes rotational lever-arm term.
    R=T_body_radar[:3,:3]; t=T_body_radar[:3,3]
    v=R.T@(velocity_body+np.cross(omega_body,t))
    return -np.asarray(unit_radar)@v

def estimate_velocity(unit_radar,range_rate,sigma=.15,planar=True):
    u=np.asarray(unit_radar,float); z=np.asarray(range_rate,float)
    if u.ndim!=2 or u.shape[1]!=3 or z.shape!=(len(u),) or not np.isfinite(u).all() or not np.isfinite(z).all() or not np.allclose(np.linalg.norm(u,axis=1),1) or sigma<=0:
        raise ValueError("Invalid radar returns")
    A=u[:,:2] if planar else u
    if np.linalg.matrix_rank(A)<A.shape[1]: raise ValueError("Unobservable radar velocity")
    result=least_squares(lambda v:(A@v+z)/sigma,np.zeros(A.shape[1]),loss="huber",f_scale=1.5)
    if not result.success: raise RuntimeError(result.message)
    cov=np.linalg.pinv(result.jac.T@result.jac)
    return result.x,cov

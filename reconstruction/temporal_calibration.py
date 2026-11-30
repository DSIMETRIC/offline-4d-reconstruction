"""Estimate clock offset from shared varying scalar motion signals."""
import numpy as np
from scipy.optimize import minimize_scalar

def estimate_offset(reference_t,reference_signal,sensor_t,sensor_signal,bound=.2):
    rt,rv,st,sv=map(lambda a:np.asarray(a,float),(reference_t,reference_signal,sensor_t,sensor_signal))
    if rt.ndim!=1 or st.ndim!=1 or rv.shape!=rt.shape or sv.shape!=st.shape or len(rt)<5 or len(st)<5 or not np.isfinite(np.r_[rt,rv,st,sv]).all() or np.any(np.diff(rt)<=0) or np.any(np.diff(st)<=0) or bound<=0: raise ValueError("Invalid clock signals")
    mask=(st>=rt[0]+bound)&(st<=rt[-1]-bound)
    if mask.sum()<5 or np.std(sv[mask])<1e-5: raise ValueError("Insufficient motion excitation")
    def cost(dt): return np.mean((np.interp(st[mask]+dt,rt,rv)-sv[mask])**2)
    grid=np.linspace(-bound,bound,201); values=np.array([cost(d) for d in grid]);i=int(values.argmin())
    if i==0 or i==len(grid)-1: raise ValueError("Offset outside search interior")
    r=minimize_scalar(cost,bounds=(grid[i-1],grid[i+1]),method="bounded")
    return float(r.x),float(r.fun)

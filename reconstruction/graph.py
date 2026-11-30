"""Small batch pose graph reference using SciPy; not a GTSAM backend."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from .geometry import pose, vector

@dataclass
class Edge:
    i: int
    j: int
    T_i_j: np.ndarray
    sigma: np.ndarray

def optimize(initial, edges, priors=()):
    """Anchor pose zero. Residual uses relative translation and SO(3) log.
    Priors are (index, position, sigma_xyz). Covariance is a local approximation.
    """
    n=len(initial)
    if n<2: raise ValueError("At least two poses required")
    connected={0}
    for _ in range(n):
        for e in edges:
            if e.i in connected or e.j in connected: connected.update([e.i,e.j])
    if connected!=set(range(n)): raise ValueError("Disconnected pose graph")
    def unpack(x):
        return [initial[0]]+[pose(v) for v in x.reshape(-1,6)]
    def residual(x):
        T=unpack(x)
        rows=[vector(np.linalg.inv(e.T_i_j)@np.linalg.inv(T[e.i])@T[e.j])/np.asarray(e.sigma) for e in edges]
        rows.extend((T[i][:3,3]-p)/s for i,p,s in priors)
        return np.concatenate(rows)
    x=np.concatenate([vector(t) for t in initial[1:]])
    result=least_squares(residual,x,loss="soft_l1",f_scale=2.,max_nfev=150)
    if not result.success: raise RuntimeError(result.message)
    H=result.jac.T@result.jac
    rank=np.linalg.matrix_rank(H)
    covariance=np.linalg.inv(H) if rank==len(x) else None
    return unpack(result.x), {"initial_cost":float(np.sum(residual(x)**2)), "final_cost":float(np.sum(residual(result.x)**2)), "rank":int(rank),"dimension":len(x),"local_covariance_diagonal":None if covariance is None else np.diag(covariance).tolist()}

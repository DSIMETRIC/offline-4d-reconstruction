"""SE(3) transforms use T_world_sensor, column-vector convention."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

def pose(v):
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec(v[3:]).as_matrix()
    T[:3,3] = v[:3]
    return T

def vector(T):
    return np.r_[T[:3,3], Rotation.from_matrix(T[:3,:3]).as_rotvec()]

def apply(T, p):
    return p @ T[:3,:3].T + T[:3,3]

def fit(a, b):
    ac, bc = a.mean(0), b.mean(0)
    U, s, Vt = np.linalg.svd((a-ac).T @ (b-bc))
    if s[1] < 1e-10:
        raise ValueError("Degenerate correspondence geometry")
    D = np.eye(3); D[-1,-1] = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ D @ U.T
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = bc-R@ac
    return T

def register(source, target, initial=None, gate=.8, iterations=35):
    T = np.eye(4) if initial is None else initial.copy()
    tree = cKDTree(target)
    for _ in range(iterations):
        p = apply(T, source)
        d, j = tree.query(p)
        mask = d < gate
        if mask.sum() < 12:
            raise ValueError("Insufficient overlap")
        cutoff = np.quantile(d[mask], .85)
        mask &= d <= cutoff + 1e-12
        if mask.sum() < 6:
            raise ValueError("Insufficient inliers")
        delta = fit(p[mask], target[j[mask]])
        T = delta @ T
        if np.linalg.norm(vector(delta)) < 1e-6:
            break
    d, _ = tree.query(apply(T, source))
    good = d < gate
    if good.mean() < .35:
        raise ValueError("Low overlap")
    return T, {"overlap": float(good.mean()), "rmse_m": float(np.sqrt(np.mean(d[good]**2)))}

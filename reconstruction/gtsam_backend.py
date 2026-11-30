"""Optional GTSAM Pose3 backend. Edge sigmas are translation then rotation."""
import numpy as np

def optimize_gtsam(initial, edges, priors=()):
    import gtsam as g
    n=len(initial)
    if n<2: raise ValueError("At least two poses required")
    connected={0}
    for _ in range(n):
        for e in edges:
            if not (0<=e.i<n and 0<=e.j<n): raise ValueError("Invalid edge index")
            if e.i in connected or e.j in connected: connected.update((e.i,e.j))
    if len(connected)!=n: raise ValueError("Disconnected pose graph")
    graph=g.NonlinearFactorGraph(); values=g.Values()
    key=lambda i:g.symbol("x",i)
    for i,T in enumerate(initial): values.insert(key(i),g.Pose3(T))
    graph.add(g.PriorFactorPose3(key(0),g.Pose3(initial[0]),g.noiseModel.Isotropic.Sigma(6,1e-6)))
    for e in edges:
        s=np.asarray(e.sigma,float)
        if s.shape!=(6,) or not np.isfinite(s).all() or np.any(s<=0): raise ValueError("Invalid edge noise")
        noise=g.noiseModel.Diagonal.Sigmas(np.r_[s[3:],s[:3]])
        robust=g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(1.345),noise)
        graph.add(g.BetweenFactorPose3(key(e.i),key(e.j),g.Pose3(e.T_i_j),robust))
    for i,p,s in priors:
        graph.add(g.GPSFactor(key(i),np.asarray(p,float),g.noiseModel.Diagonal.Sigmas(np.asarray(s,float))))
    result=g.LevenbergMarquardtOptimizer(graph,values).optimize()
    poses=[result.atPose3(key(i)).matrix() for i in range(n)]
    cov=None
    try:
        marg=g.Marginals(graph,result)
        cov=[np.diag(marg.marginalCovariance(key(i))).tolist() for i in range(n)]
    except RuntimeError: pass
    return poses,{"backend":"gtsam","initial_cost":float(graph.error(values)),"final_cost":float(graph.error(result)),"marginal_diagonal_rotation_then_translation":cov,"uncertainty":"local approximation under assumed factor noise"}

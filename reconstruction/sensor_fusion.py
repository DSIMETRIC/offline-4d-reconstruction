"""Offline joint pose/velocity graph using GTSAM CustomFactors.
Nominal IMU deltas use fixed biases; factor noise is supplied, not calibrated.
All poses map body to world; velocities are world-frame. Radar returns static-only.
"""
import numpy as np
from .radar import predict_doppler
from .camera import project

def optimize(initial, velocities, lidar_edges, imu_edges, radar, gnss, visual=()):
    import gtsam as g
    n=len(initial)
    if n<2 or np.asarray(velocities).shape!=(n,3): raise ValueError("Invalid initial states")
    graph=g.NonlinearFactorGraph();values=g.Values()
    X=lambda i:g.symbol("x",i)
    V=lambda i:g.symbol("v",i)
    for i,(T,v) in enumerate(zip(initial,velocities)):
        values.insert(X(i),g.Pose3(T));values.insert(V(i),np.asarray(v,float))
    graph.add(g.PriorFactorPose3(X(0),g.Pose3(initial[0]),g.noiseModel.Isotropic.Sigma(6,1e-5)))
    graph.add(g.PriorFactorVector(V(0),np.asarray(velocities[0],float),g.noiseModel.Isotropic.Sigma(3,.5)))
    def custom(keys,types,fn,sigma):
        sigma=np.asarray(sigma,float)
        if not np.isfinite(sigma).all() or np.any(sigma<=0): raise ValueError("Invalid factor noise")
        def callback(f,vals,H):
            args=[vals.atPose3(k) if t=="pose" else vals.atVector(k) for k,t in zip(keys,types)]
            r=np.asarray(fn(*args),float).ravel()
            if H is not None:
                eps=1e-6
                for i,t in enumerate(types):
                    J=np.zeros((len(r),6 if t=="pose" else 3))
                    for j in range(J.shape[1]):
                        d=np.zeros(J.shape[1]);d[j]=eps
                        a=args.copy();b=args.copy()
                        a[i]=args[i].retract(d) if t=="pose" else args[i]+d
                        b[i]=args[i].retract(-d) if t=="pose" else args[i]-d
                        J[:,j]=(np.asarray(fn(*a)).ravel()-np.asarray(fn(*b)).ravel())/(2*eps)
                    H[i]=np.asfortranarray(J)
            return r
        noise=g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(1.345),g.noiseModel.Diagonal.Sigmas(sigma))
        graph.add(g.CustomFactor(noise,keys,callback))
    for e in lidar_edges:
        s=np.asarray(e.sigma)
        graph.add(g.BetweenFactorPose3(X(e.i),X(e.j),g.Pose3(e.T_i_j),g.noiseModel.Diagonal.Sigmas(np.r_[s[3:],s[:3]])))
    gravity=np.array([0.,0.,-9.81])
    for i,j,delta,sigma in imu_edges:
        dR,dv,dp,dt=delta
        def residual(a,va,b,vb,dR=dR,dv=dv,dp=dp,dt=dt):
            R=a.rotation().matrix();Ri=R.T
            rot=g.Rot3.Logmap(g.Rot3(dR.T@Ri@b.rotation().matrix()))
            return np.r_[rot,Ri@(vb-va-gravity*dt)-dv,Ri@(b.translation()-a.translation()-va*dt-.5*gravity*dt**2)-dp]
        custom([X(i),V(i),X(j),V(j)],["pose","vector","pose","vector"],residual,sigma)
    for i,u,z,omega,T,sigma in radar:
        def residual(a,v,u=u,z=z,omega=omega,T=T):
            return predict_doppler(u,a.rotation().matrix().T@v,omega,T)-z
        custom([X(i),V(i)],["pose","vector"],residual,np.full(len(z),sigma))
    for i,p,s in gnss:
        graph.add(g.GPSFactor(X(i),np.asarray(p,float),g.noiseModel.Diagonal.Sigmas(np.asarray(s,float))))
    for i,landmarks,pixels,K,T_body_camera,sigma in visual:
        def residual(a,landmarks=landmarks,pixels=pixels,K=K,T_body_camera=T_body_camera):
            return (project(landmarks,K,a.matrix()@T_body_camera)-pixels).ravel()
        custom([X(i)],["pose"],residual,np.full(pixels.size,sigma))
    result=g.LevenbergMarquardtOptimizer(graph,values).optimize()
    poses=[result.atPose3(X(i)).matrix() for i in range(n)]
    vels=np.stack([result.atVector(V(i)) for i in range(n)])
    covariance=None
    try:
        m=g.Marginals(graph,result)
        covariance=[m.marginalCovariance(X(i)).tolist() for i in range(n)]
    except RuntimeError: pass
    return poses,vels,{"initial_cost":float(graph.error(values)),"final_cost":float(graph.error(result)),"pose_covariance_local_rotation_first":covariance}

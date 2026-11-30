"""Deterministic five-sensor reference fixture, not a real dataset benchmark."""
import argparse,json
from pathlib import Path
import numpy as np
from reconstruction.geometry import pose,apply
from reconstruction.graph import Edge
from reconstruction.imu import preintegrate
from reconstruction.radar import directions,predict_doppler
from reconstruction.camera import project
from reconstruction.sensor_fusion import optimize

def run(out):
    rng=np.random.default_rng(42);n=5;dt=.5;v=np.array([1.,.2,0.])
    truth=[pose(np.r_[v*i*dt,np.zeros(3)]) for i in range(n)]
    initial=[T.copy() for T in truth]
    for T in initial[1:]: T[:3,3]+=rng.normal(0,.12,3)
    velocities=np.repeat((v+[.1,-.1,.05])[None],n,axis=0)
    edges=[Edge(i,i+1,np.linalg.inv(truth[i])@truth[i+1],np.full(6,.05)) for i in range(n-1)]
    t=np.linspace(0,dt,11)
    delta=preintegrate(t,np.tile([0.,0.,9.81],(11,1)),np.zeros((11,3)))
    imu=[(i,i+1,delta,np.full(9,.04)) for i in range(n-1)]
    u=directions(np.linspace(-1,1,16),np.linspace(-.2,.2,16));T=np.eye(4)
    radar=[(i,u,predict_doppler(u,v,np.zeros(3),T),np.zeros(3),T,.08) for i in range(n)]
    gnss=[(i,truth[i][:3,3],np.full(3,.1)) for i in range(n)]
    points=rng.uniform([-2,-2,6],[3,3,10],(8,3));K=np.array([[400,0,320],[0,400,240],[0,0,1.]])
    visual=[(i,points,project(points,K,truth[i]),K,T,1.) for i in range(n)]
    fitted,vel,report=optimize(initial,velocities,edges,imu,radar,gnss,visual)
    def ate(p):return float(np.sqrt(np.mean([np.sum((a[:3,3]-b[:3,3])**2) for a,b in zip(p,truth)])))
    report.update(initial_ate_m=ate(initial),refined_ate_m=ate(fitted),velocity_rmse_mps=float(np.sqrt(np.mean((vel-v)**2))),fixture="synthetic exact constraints and known landmarks")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    np.savez(out/"fusion.npz",poses=fitted,velocities=vel,reference_poses=truth)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs/fusion");a=p.parse_args()
    print(json.dumps(run(a.out),indent=2))

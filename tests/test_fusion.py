import numpy as np
import pytest
from reconstruction.geometry import pose,apply
from reconstruction.radar import directions,predict_doppler,estimate_velocity
from reconstruction.radar_lidar_calibration import calibrate
from reconstruction.temporal_calibration import estimate_offset
from reconstruction.imu import preintegrate
from reconstruction.deskew import deskew

def test_radar_velocity():
    u=directions(np.linspace(-1,1,20),0.)
    v=np.array([2.,-.4,0.]);z=predict_doppler(u,v,np.zeros(3),np.eye(4))
    got,_=estimate_velocity(u,z)
    np.testing.assert_allclose(got,v[:2],atol=1e-6)

def test_calibration():
    p=np.random.default_rng(1).normal(size=(30,3));T=pose(np.array([.3,.2,.1,.02,-.03,.04]))
    got,report=calibrate(p,apply(T,p))
    assert report["rank"]==6
    np.testing.assert_allclose(got,T,atol=1e-8)

def test_clock():
    t=np.linspace(0,5,1001);s=np.sin(t*3)+.2*np.cos(t*7)
    got,_=estimate_offset(t,s,t-.07,s)
    assert abs(got-.07)<1e-4

def test_imu():
    t=np.linspace(0,1,101);R,v,p,dt=preintegrate(t,np.tile([1.,0,0],(101,1)),np.zeros((101,3)))
    np.testing.assert_allclose(v,[1,0,0],atol=1e-9)
    np.testing.assert_allclose(p,[.5,0,0],atol=1e-9)

def test_deskew():
    T=np.eye(4);U=T.copy();U[0,3]=1
    got=deskew(np.array([[2.,0,0],[1.,0,0]]),[0,1],[0,1],[T,U],0)
    np.testing.assert_allclose(got,[[2,0,0],[2,0,0]])

def test_joint_graph(tmp_path):
    pytest.importorskip("gtsam")
    from run_fusion import run
    r=run(tmp_path)
    assert r["final_cost"]<r["initial_cost"]
    assert r["refined_ate_m"]<.02

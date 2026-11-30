import numpy as np
import pytest
from reconstruction.geometry import pose,apply,register
from reconstruction.calibration import Calibration,calibrate_correspondences
from reconstruction.graph import Edge,optimize
from reconstruction.dynamic import Tracker,proposals
from run_offline import run

def test_calibration_and_registration():
    p=np.random.default_rng(42).normal(size=(200,3)); T=pose(np.array([.1,.2,-.1,.03,.02,.01]))
    q=apply(T,p)
    np.testing.assert_allclose(calibrate_correspondences(p,q).T_body_lidar,T,atol=1e-10)
    fitted,_=register(p,q); np.testing.assert_allclose(fitted,T,atol=1e-5)
    with pytest.raises(ValueError): Calibration(np.zeros((4,4)))

def test_graph():
    a=np.eye(4); b=pose(np.array([1.,0,0,0,0,0])); c=b@b
    initial=[a,pose(np.array([1.2,0,0,0,0,0])),pose(np.array([2.4,0,0,0,0,0]))]
    edges=[Edge(0,1,b,np.ones(6)),Edge(1,2,b,np.ones(6)),Edge(0,2,c,np.ones(6))]
    fitted,report=optimize(initial,edges)
    assert report["final_cost"]<report["initial_cost"]
    np.testing.assert_allclose(fitted[-1],c,atol=1e-5)

def test_tracking():
    rng=np.random.default_rng(1); bg=rng.normal(0,.1,(50,3)); actor=rng.normal([3,0,0],.04,(20,3))
    t=Tracker(); a=t.update(0,proposals(np.vstack([bg,actor]),bg)); b=t.update(1,[actor+[.2,0,0]])
    assert a==b and len(t.tracks)==1

def test_end_to_end(tmp_path):
    r=run(tmp_path)
    assert r["refined_ate_m"]<.15
    assert r["tracks"]==2
    assert (tmp_path/"reconstruction.npz").exists()

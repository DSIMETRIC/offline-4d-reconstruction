import numpy as np
import pytest
from reconstruction.tsdf import TSDF
from reconstruction.kitti import read_scan,load
from reconstruction.graph import Edge

def test_tsdf_plane():
    v=TSDF([-.2,-.2,.5],(8,8,20),.05,.15)
    K=np.array([[40,0,32],[0,40,32],[0,0,1.]])
    v.integrate(np.ones((64,64)),K,np.eye(4))
    p=v.surface_points()
    assert len(p)>0 and np.max(np.abs(p[:,2]-1))<.04
    assert np.any(v.weights==0)

def test_kitti_fixture(tmp_path):
    folder=tmp_path/"sequences"/"00";(folder/"velodyne").mkdir(parents=True)
    (folder/"calib.txt").write_text("Tr: 1 0 0 0 0 1 0 0 0 0 1 0\n")
    (folder/"times.txt").write_text("0\n0.1\n")
    for i in range(2): np.ones((10,4),dtype="<f4").tofile(folder/"velodyne"/f"{i:06d}.bin")
    scans,times,truth=load(tmp_path)
    assert len(scans)==2 and truth is None and scans[0].shape==(10,3)

def test_optional_gtsam():
    pytest.importorskip("gtsam")
    from reconstruction.gtsam_backend import optimize_gtsam
    a=np.eye(4);b=a.copy();b[0,3]=1
    initial=b.copy();initial[0,3]=1.2
    poses,report=optimize_gtsam([a,initial],[Edge(0,1,b,np.ones(6))])
    assert report["final_cost"]<report["initial_cost"]
    np.testing.assert_allclose(poses[1],b,atol=1e-5)

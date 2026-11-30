import numpy as np
import pytest
from reconstruction.colmap_free import camera_poses,lidar_depth,initialize
from run_colmap_free import run

def test_pose_chain():
    B=np.eye(4)[None];E=B.copy();B[0,0,3]=2;E[0,1,3]=1
    np.testing.assert_allclose(camera_poses(B,E,[0],[0])[0,:3,3],[2,1,0])

def test_depth_zbuffer():
    p=np.array([[0,0,2],[0,0,3],[0,0,-1.]])
    K=np.array([[10,0,2],[0,10,2],[0,0,1.]])
    d=lidar_depth(p,K,np.eye(4),5,5)
    assert d[2,2]==2 and np.count_nonzero(d)==1

def test_prepare(tmp_path):
    T=np.repeat(np.eye(4)[None],3,axis=0);K=np.repeat(np.array([[10,0,4],[0,10,4],[0,0,1.]])[None],3,axis=0)
    p=np.array([[0,0,2],[.2,0,2],[0,.2,2.]])
    rgb=np.full((3,9,9,3),.25)
    f=tmp_path/"fusion.npz";d=tmp_path/"views.npz"
    np.savez(f,poses=T)
    np.savez(d,rgb=rgb,intrinsics=K,body_camera=T[:1],body_indices=np.arange(3),camera_indices=np.zeros(3,int),train_lidar_world=p,evaluation_lidar_world=p.copy(),train_indices=np.array([0,1]),test_indices=np.array([2]))
    r=run(d,f,tmp_path/"out")
    assert r["status"]=="PREPARED" and r["gaussians"]==3
    with np.load(tmp_path/"out"/"initial_gaussians.npz") as a: np.testing.assert_allclose(a["colors"],.25)

import numpy as np
from scipy.spatial.transform import Rotation
from reconstruction.dynamic_gaussians import Trajectory,initialize_model,compose,actors_from_tracks
from run_dynamic_gaussians import run

def test_rigid_pose_and_orientation():
    poses=np.repeat(np.eye(4)[None],2,axis=0)
    poses[1,:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
    poses[1,0,3]=2
    tr=Trajectory([0,2],poses,3)
    m=initialize_model([[1,0,0]])
    s=compose(m,{7:(m,tr)},1)
    np.testing.assert_allclose(s["means"][1],[1+2**-.5,2**-.5,0],atol=1e-8)
    np.testing.assert_allclose(Rotation.from_quat(s["quaternions"][1,[1,2,3,0]]).as_matrix(),tr.at(1)[:3,:3])
    assert s["actor_ids"].tolist()==[-1,7]

def test_no_extrapolation_or_gap_bridge():
    tr=Trajectory([0,2],np.repeat(np.eye(4)[None],2,axis=0),.5)
    assert tr.at(-1) is None and tr.at(1) is None and tr.at(3) is None
    assert tr.at(0) is not None

def test_training_only_geometry():
    tracks={"0":[{"frame":0,"center":[0,0,0],"object_points":[[0,0,0]]},{"frame":1,"center":[1,0,0],"object_points":[[10,0,0]]}]}
    a=actors_from_tracks(tracks,[0,.1],[0])
    assert len(a[0][0]["means"])==1
    np.testing.assert_allclose(a[0][1].at(.1)[:3,3],[1,0,0])

def test_pipeline(tmp_path):
    import json
    p=tmp_path/"reconstruction.npz";q=tmp_path/"tracks.json"
    np.savez(p,poses=np.repeat(np.eye(4)[None],2,axis=0),static_points=[[0,0,4]])
    q.write_text(json.dumps({"1":[{"frame":0,"center":[1,0,4],"object_points":[[0,0,0]]},{"frame":1,"center":[2,0,4],"object_points":[[0,0,0]]}]}))
    r=run(p,q,tmp_path/"out")
    assert r["actors"]==1 and r["snapshots"][1]["active_actors"]==1
    with np.load(tmp_path/"out"/"frame_0001.npz") as d: np.testing.assert_allclose(d["means"][1],[2,0,4])

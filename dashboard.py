"""Local read-only visualization of generated reconstruction artifacts."""
from pathlib import Path
import json
import numpy as np
import streamlit as st
import plotly.graph_objects as go
st.set_page_config(page_title="Offline 4D Reconstruction",layout="wide")
st.title("DSIMETRIC | Offline 4D Reconstruction")
root=Path(st.text_input("Artifact directory","outputs/phases234"))
st.caption("Research artifacts only; synthetic results are not real-world validation.")
if (root/"reconstruction.npz").is_file():
    with np.load(root/"reconstruction.npz",allow_pickle=False) as d:
        p=d["static_points"]; poses=d["poses"][:,:3,3]; ref=d["reference_poses"][:,:3,3]
    p=p[::max(1,len(p)//20000)]
    fig=go.Figure(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode="markers",marker=dict(size=2,color=p[:,2],colorscale="Viridis"),name="Static observations"))
    for name,q in [("Estimated trajectory",poses),("Reference trajectory",ref)]:
        fig.add_scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode="lines+markers",name=name)
    if (root/"tracks.json").exists():
        for key,track in json.loads((root/"tracks.json").read_text()).items():
            q=np.array([v["center"] for v in track])
            fig.add_scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode="lines+markers",name="Actor "+key)
    fig.update_layout(scene_aspectmode="data",height=650)
    st.plotly_chart(fig,use_container_width=True)
for name in ["report.json","quality.json","batch.json"]:
    if (root/name).is_file():
        st.subheader(name);st.json(json.loads((root/name).read_text()))
if (root/"semantic_map.npz").is_file():
    with np.load(root/"semantic_map.npz",allow_pickle=False) as d:
        p=d["points"]; labels=d["labels"]; accepted=d["accepted"]
    fig=go.Figure()
    for k in np.unique(labels):
        mask=(labels==k)&accepted;q=p[mask]
        fig.add_scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode="markers",marker=dict(size=3),name=f"Accepted class {k}")
    fig.update_layout(scene_aspectmode="data")
    st.plotly_chart(fig,use_container_width=True)

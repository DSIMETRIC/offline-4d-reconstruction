"""Residual motion proposals, Euclidean clustering and gated tracking."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

def clusters(points, radius=.45, minimum=8):
    if not len(points): return []
    tree=cKDTree(points); seen=set(); result=[]
    for i in range(len(points)):
        if i in seen: continue
        queue=[i]; seen.add(i); group=[]
        while queue:
            k=queue.pop(); group.append(k)
            for j in tree.query_ball_point(points[k],radius):
                if j not in seen: seen.add(j); queue.append(j)
        if len(group)>=minimum: result.append(points[group])
    return result

def proposals(points, background, threshold=.35):
    # Novel geometry is not necessarily motion: static map coverage matters.
    distance,_=cKDTree(background).query(points)
    return clusters(points[distance>threshold])

class Tracker:
    def __init__(self, gate=1.5, max_gap=2):
        self.gate=gate; self.max_gap=max_gap; self.tracks={}; self.next_id=0
    def update(self, frame, detections):
        centers=np.array([p.mean(0) for p in detections]).reshape(-1,3)
        active=[k for k,v in self.tracks.items() if frame-v[-1]["frame"]<=self.max_gap]
        assigned={}
        if active and len(centers):
            predicted=[]
            for k in active:
                h=self.tracks[k]; last=h[-1]; c=np.array(last["center"])
                if len(h)>1:
                    prev=h[-2]; c=c+(c-np.array(prev["center"]))*(frame-last["frame"])/(last["frame"]-prev["frame"])
                predicted.append(c)
            cost=np.linalg.norm(np.asarray(predicted)[:,None]-centers[None],axis=2)
            rows,cols=linear_sum_assignment(np.where(cost<=self.gate,cost,1e6))
            for i,j in zip(rows,cols):
                if cost[i,j]<=self.gate: assigned[j]=active[i]
        for j,c in enumerate(centers):
            if j not in assigned:
                assigned[j]=self.next_id; self.next_id+=1
            self.tracks.setdefault(assigned[j],[]).append({"frame":frame,"center":c.tolist(),"object_points":(detections[j]-c).tolist()})
        return assigned

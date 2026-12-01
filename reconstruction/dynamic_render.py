"""Joint static/actor differentiable RGB+expected-depth rasterization.
Actor trajectories fixed; gradients update local Gaussian parameters.
"""
import numpy as np

def train(static,actors,images,K,poses,times,depth,train_ids,test_ids,steps=300,device="cuda"):
    import torch
    from gsplat import rasterization
    from scipy.spatial.transform import Rotation
    from .dynamic_gaussians import validate_model
    if steps<1 or not len(train_ids) or not len(test_ids): raise ValueError("Invalid training split")
    tt=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    models={-1:static,**{k:m for k,(m,_) in actors.items()}}
    params={}
    for k,m in models.items():
        m=validate_model(m)
        anchor=tt(m["means"]);q=tt(m["quaternions"]).clone().requires_grad_()
        params[k]=(anchor,anchor.clone().requires_grad_(),tt(m["scales"]).log().requires_grad_(),q,torch.logit(tt(m["opacity"]).clamp(.01,.99)).requires_grad_(),torch.logit(tt(m["colors"]).clamp(.01,.99)).requires_grad_())
    opt=torch.optim.Adam([p for v in params.values() for p in v[1:]],lr=.003)
    rgb,D,intr,view=tt(images),tt(depth),tt(K),torch.linalg.inv(tt(poses))
    h,w=images.shape[1:3]
    def multiply(a,b):
        aw,av=a[:1],a[1:];bw,bv=b[:,:1],b[:,1:]
        return torch.cat([aw*bw-(av*bv).sum(-1,keepdim=True),aw*bv+bw*av+torch.linalg.cross(av.expand_as(bv),bv)],-1)
    def render(j):
        parts=[]
        for k,(_,m,s,q,o,c) in params.items():
            q=torch.nn.functional.normalize(q,dim=-1)
            if k!=-1:
                T=actors[k][1].at(times[j])
                if T is None: continue
                m=m@tt(T[:3,:3]).T+tt(T[:3,3])
                r=tt(Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]])
                q=multiply(r,q)
            parts.append((m,q,s.clamp(-8,2).exp(),o.sigmoid(),c.sigmoid()))
        args=[torch.cat(x) for x in zip(*parts)]
        return rasterization(*args,view[j:j+1],intr[j:j+1],w,h,render_mode="RGB+ED")[:2]
    losses=[]
    for i in range(steps):
        j=int(train_ids[i%len(train_ids)]);r,a=render(j);mask=D[j]>0
        loss=(r[0,:,:3]-rgb[j]).abs().mean()
        if mask.any(): loss=loss+.2*((r[0,:,:,3][mask]-D[j][mask]).abs().mean()+(1-a[0,:,:,0][mask]).mean())
        loss=loss+.1*torch.stack([(v[1]-v[0]).square().mean() for v in params.values()]).mean()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
        opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    metrics=[]
    with torch.no_grad():
        for j in test_ids:
            j=int(j);r,a=render(j);mask=D[j]>0
            mse=float((r[0,:,:3]-rgb[j]).square().mean())
            metrics.append(dict(view=j,psnr_db=float(-10*np.log10(max(mse,1e-12))),depth_mae_m=float((r[0,:,:,3][mask]-D[j][mask]).abs().mean()) if mask.any() else None,depth_pixels=int(mask.sum()),mean_alpha_on_depth=float(a[0,:,:,0][mask].mean()) if mask.any() else None))
    result={}
    for k,(_,m,s,q,o,c) in params.items():
        result[k]=dict(zip(("means","scales","quaternions","opacity","colors"),[v.detach().cpu().numpy() for v in (m,s.clamp(-8,2).exp(),torch.nn.functional.normalize(q,dim=-1),o.sigmoid(),c.sigmoid())]))
    return result,dict(loss=losses,held_out=metrics)

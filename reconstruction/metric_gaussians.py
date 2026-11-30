"""Experimental fixed-count RGB + metric depth Gaussian optimization."""
import numpy as np

def train(points,colors,scales,images,K,poses,depth,train_ids,test_ids,steps=300,depth_weight=.2,geometry_weight=.1,device="cuda"):
    import torch
    from gsplat import rasterization
    if steps<1 or depth_weight<0 or geometry_weight<0: raise ValueError("Invalid training configuration")
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    anchor=tensor(points);means=anchor.clone().requires_grad_()
    logscale=tensor(scales).log().requires_grad_()
    q=torch.zeros((len(points),4),device=device);q[:,0]=1;q.requires_grad_()
    opacity=torch.zeros(len(points),device=device,requires_grad=True)
    rgb_logits=torch.logit(tensor(colors).clamp(.01,.99)).requires_grad_()
    rgb=tensor(images);D=tensor(depth);intr=tensor(K);view=torch.linalg.inv(tensor(poses))
    opt=torch.optim.Adam([means,logscale,q,opacity,rgb_logits],lr=.003)
    h,w=images.shape[1:3]
    def render(j):
        return rasterization(means,torch.nn.functional.normalize(q,dim=-1),logscale.clamp(-8,2).exp(),opacity.sigmoid(),rgb_logits.sigmoid(),view[j:j+1],intr[j:j+1],w,h,render_mode="RGB+ED")[:2]
    history=[]
    for step in range(steps):
        j=int(train_ids[step%len(train_ids)])
        rendered,alpha=render(j);im=rendered[0,:,:3];z=rendered[0,:,:,3]
        mask=D[j]>0
        photometric=(im-rgb[j]).abs().mean()
        geometric=(z[mask]-D[j][mask]).abs().mean() if mask.any() else z.sum()*0
        # Encourage opacity at observed LiDAR pixels; no alpha-based exclusion.
        coverage=(1-alpha[0,:,:,0][mask]).mean() if mask.any() else z.sum()*0
        reg=(means-anchor).square().mean()
        loss=photometric+depth_weight*(geometric+coverage)+geometry_weight*reg
        opt.zero_grad();loss.backward();opt.step()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite optimization loss")
        history.append(float(loss.detach()))
    results=[]
    with torch.no_grad():
        for j in test_ids:
            j=int(j);r,a=render(j);im=r[0,:,:3];z=r[0,:,:,3];mask=D[j]>0
            mse=float((im-rgb[j]).square().mean())
            results.append({"view":j,"psnr_db":float(-10*np.log10(max(mse,1e-12))),"rgb_mae":float((im-rgb[j]).abs().mean()),"depth_mae_m":float((z[mask]-D[j][mask]).abs().mean()) if mask.any() else None,"depth_pixels":int(mask.sum()),"mean_alpha_on_depth":float(a[0,:,:,0][mask].mean()) if mask.any() else None})
    return {"means":means.detach().cpu().numpy(),"scales":logscale.clamp(-8,2).exp().detach().cpu().numpy(),"quaternions":torch.nn.functional.normalize(q,dim=-1).detach().cpu().numpy(),"opacity":opacity.sigmoid().detach().cpu().numpy(),"colors":rgb_logits.sigmoid().detach().cpu().numpy()}, {"loss":history,"held_out":results}

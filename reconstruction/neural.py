"""Optional differentiable static 3DGS baseline; calibrated RGB views required."""
def train_gaussians(points, images, intrinsics, world_camera, steps=100, device="cuda"):
    import torch
    from gsplat import rasterization
    if steps<1 or len(images)<1 or len(points)<1: raise ValueError("Empty training input")
    means=torch.tensor(points,dtype=torch.float32,device=device).requires_grad_()
    n=len(means)
    scales=torch.full((n,3),-3.,device=device,requires_grad=True)
    quats=torch.zeros((n,4),device=device);quats[:,0]=1;quats.requires_grad_()
    opacity=torch.zeros(n,device=device,requires_grad=True)
    colors=torch.zeros((n,3),device=device,requires_grad=True)
    opt=torch.optim.Adam([means,scales,quats,opacity,colors],lr=.005)
    view=torch.linalg.inv(torch.as_tensor(world_camera,dtype=torch.float32,device=device))
    K=torch.as_tensor(intrinsics,dtype=torch.float32,device=device)
    rgb=torch.as_tensor(images,dtype=torch.float32,device=device)
    if rgb.ndim!=4 or rgb.shape[-1]!=3 or len(rgb)!=len(view) or len(rgb)!=len(K) or not torch.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1: raise ValueError("Expected normalized calibrated RGB images")
    losses=[]
    for i in range(steps):
        j=i%len(rgb);h,w=rgb.shape[1:3]
        rendered,_,_=rasterization(means,torch.nn.functional.normalize(quats,dim=-1),scales.exp(),opacity.sigmoid(),colors.sigmoid(),view[j:j+1],K[j:j+1],w,h)
        loss=(rendered[0]-rgb[j]).abs().mean()
        opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    return {"means":means.detach().cpu().numpy(),"scales":scales.exp().detach().cpu().numpy(),"quaternions":torch.nn.functional.normalize(quats,dim=-1).detach().cpu().numpy(),"opacity":opacity.sigmoid().detach().cpu().numpy(),"colors":colors.sigmoid().detach().cpu().numpy(),"training_l1":losses}

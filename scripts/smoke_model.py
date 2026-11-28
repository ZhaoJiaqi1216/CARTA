from train_baseline import BACKBONES
import sys,torch
name=sys.argv[1];torch.manual_seed(17);torch.set_num_threads(2)
net=BACKBONES[name](5).cuda().train()
grid=torch.stack(torch.meshgrid(torch.arange(16),torch.arange(16),torch.arange(8),indexing='ij'),-1).view(1,-1,3).int().cuda().repeat(2,1,1)
xyz=grid.float()*.02;xyz-=xyz.mean(1,keepdim=True)
y=torch.randint(5,(2,2048),device='cuda')
out=net(xyz,grid);loss=torch.nn.functional.cross_entropy(out.transpose(1,2),y);loss.backward()
assert out.shape==(2,2048,5) and torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
print('upstream smoke passed',name,loss.item(),torch.cuda.max_memory_allocated()/2**30)

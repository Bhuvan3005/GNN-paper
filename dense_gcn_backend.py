"""Explicit fallback for fixed 13-node patient graphs, not PyG."""
import torch
from torch import nn
from torch.utils.data import DataLoader as TorchLoader
class Data:
    def __init__(self, **kw): self.__dict__.update(kw)
    def to(self, device):
        for k,v in vars(self).items():
            if isinstance(v,torch.Tensor): setattr(self,k,v.to(device))
        return self
def collate(items):
    n=items[0].x.shape[0]; b=len(items)
    assert all(g.x.shape[0]==n and torch.equal(g.edge_index,items[0].edge_index) for g in items)
    return Data(x=torch.stack([g.x for g in items]).reshape(b*n,-1),y=torch.cat([g.y for g in items]),edge_index=items[0].edge_index,batch=torch.arange(b).repeat_interleave(n),num_graphs=b)
class DataLoader(TorchLoader):
    def __init__(self,dataset,**kw): super().__init__(dataset,collate_fn=collate,**kw)
class GCNConv(nn.Module):
    def __init__(self,i,o):
        super().__init__(); self.lin=nn.Linear(i,o,bias=False); self.bias=nn.Parameter(torch.zeros(o)); nn.init.xavier_uniform_(self.lin.weight)
    def forward(self,x,edge_index):
        n=13; a=torch.eye(n,device=x.device,dtype=x.dtype); a[edge_index[1],edge_index[0]]=1
        d=a.sum(1).rsqrt(); a=d[:,None]*a*d[None,:]
        z=self.lin(x).reshape(-1,n,self.lin.out_features)
        return (a@z).reshape(-1,self.lin.out_features)+self.bias
def global_mean_pool(x,batch): return x.reshape(-1,13,x.shape[-1]).mean(1)
def global_max_pool(x,batch): return x.reshape(-1,13,x.shape[-1]).max(1).values
def global_add_pool(x,batch): return x.reshape(-1,13,x.shape[-1]).sum(1)

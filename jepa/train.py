import argparse, copy, csv, time, math, pathlib, pickle
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(2)
class Linear(nn.Module):
 def __init__(self,a,b,k,anti):
  super().__init__(); assert a%k==0
  self.w=nn.Parameter(torch.randn(b,a//k)/math.sqrt(a)); self.bias=nn.Parameter(torch.zeros(b))
  self.register_buffer('sign',torch.tensor([[(-1 if anti and (i&j).bit_count()%2 else 1) for j in range(k)] for i in range(b)],dtype=torch.float32))
 def forward(self,x): return F.linear(x,(self.w[:,None,:]*self.sign[:,:,None]).flatten(1),self.bias)
class Block(nn.Module):
 def __init__(self,d,k,anti):
  super().__init__(); self.n=nn.LayerNorm(d); self.n2=nn.LayerNorm(d); self.qkv=Linear(d,3*d,k,anti); self.o=Linear(d,d,k,anti); self.a=Linear(d,4*d,k,anti); self.b=Linear(4*d,d,k,anti)
 def forward(self,x):
  B,T,D=x.shape; q,k,v=self.qkv(self.n(x)).reshape(B,T,3,4,D//4).permute(2,0,3,1,4); x=x+self.o(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(B,T,D)); return x+self.b(F.gelu(self.a(self.n2(x))))
class Encoder(nn.Module):
 def __init__(self,d,k,anti):
  super().__init__(); self.patch=Linear(192,d,k,anti); self.pos=nn.Parameter(torch.randn(16,d)*.02); self.blocks=nn.Sequential(Block(d,k,anti),Block(d,k,anti)); self.norm=nn.LayerNorm(d)
 def forward(self,x,idx):
  p=F.unfold(x,8,stride=8).transpose(1,2); z=self.patch(p)+self.pos; z=z.gather(1,idx[:,:,None].expand(-1,-1,z.shape[-1])); return self.norm(self.blocks(z))
class Model(nn.Module):
 def __init__(self,d,k,anti):
  super().__init__(); self.enc=Encoder(d,k,anti); self.mask=nn.Parameter(torch.zeros(1,1,d)); self.pos=nn.Parameter(torch.randn(16,d)*.02); self.pred=Block(d,k,anti); self.out=Linear(d,d,k,anti)
 def forward(self,x,c,t):
  z=self.enc(x,c); p=self.mask+self.pos[t]; return self.out(self.pred(torch.cat([z,p],1))[:,z.shape[1]:]),z

def load(root):
 def read(name):
  with open(root/name,'rb') as f: r=pickle.load(f,encoding='bytes')
  return torch.from_numpy(r[b'data']).reshape(-1,3,32,32),torch.tensor(r[b'labels'])
 a=[read('data_batch_'+str(i)) for i in range(1,6)]; x=torch.cat([v[0] for v in a]); y=torch.cat([v[1] for v in a]); z,w=read('test_batch'); return x,y,z,w

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',type=pathlib.Path); p.add_argument('--smoke',action='store_true'); p.add_argument('--steps',type=int,default=1000); p.add_argument('--seeds',type=int,default=3); p.add_argument('--out',default='results.csv'); args=p.parse_args()
 if args.smoke:
  x=torch.randint(256,(80,3,32,32),dtype=torch.uint8); y=torch.arange(80)%10; v=x[:40]; w=y[:40]; args.steps=2; args.seeds=1
 else:
  if args.data is None: p.error('--data must point to extracted cifar-10-batches-py')
  x,y,v,w=load(args.data)
 rows=[]
 for seed in range(args.seeds):
  for name,d,k,anti in [('dense',64,1,False),('small',32,1,False),('sym4',64,4,False),('anti2',64,2,True),('anti4',64,4,True),('anti8',64,8,True)]:
   torch.manual_seed(seed); g=torch.Generator().manual_seed(seed); m=Model(d,k,anti); target=copy.deepcopy(m.enc).requires_grad_(False); opt=torch.optim.AdamW(m.parameters(),lr=.001); start=time.perf_counter()
   for step in range(args.steps):
    a=x[torch.randint(len(x),(32,),generator=g)].float()/127.5-1; ids=torch.rand(32,16,generator=g).argsort(1); c,t=ids[:,:8],ids[:,8:]; pred,z=m(a,c,t)
    with torch.no_grad(): q=target(a,ids.sort(1).values).gather(1,t[:,:,None].expand(-1,-1,d))
    loss=F.mse_loss(pred,q)+F.relu(.5-z.flatten(0,1).std(0)).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
     for u,b in zip(target.parameters(),m.enc.parameters()): u.lerp_(b,.02)
   @torch.no_grad()
   def features(data):
    return torch.cat([m.enc(a.float()/127.5-1,torch.arange(16).expand(len(a),-1)).mean(1) for a in data.split(128)]).numpy()
   m.eval(); za=features(x); zb=features(v); acc=LogisticRegression(max_iter=500).fit(za,y.numpy()).score(zb,w.numpy()); row=[seed,name,sum(p.numel() for p in m.parameters()),acc,float(zb.std(0).mean()),time.perf_counter()-start]; rows.append(row); print(row,flush=True)
   with open(args.out,'w') as f: writer=csv.writer(f);writer.writerow(['seed','model','trainable_params','probe_accuracy','feature_std','seconds']);writer.writerows(rows)
if __name__=='__main__':main()
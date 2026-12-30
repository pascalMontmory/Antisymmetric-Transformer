import torch, math, time, csv, pathlib, glob
from torch import nn
import torch.nn.functional as F
P=pathlib.Path(__file__).parent;torch.set_num_threads(2)
files=sorted(glob.glob('/usr/lib/python3.*/**/*.py',recursive=True))[:300]
text='\n'.join(pathlib.Path(f).read_text(errors='ignore') for f in files)[:2000000]
(P/'corpus-info.txt').write_text(str(files)+'\nCharacters: '+str(len(text)))
data=torch.tensor(list(text.encode()),dtype=torch.long);cut=int(len(data)*.9);train,val=data[:cut],data[cut:];L=48
class Linear(nn.Module):
 def __init__(self,a,b,k,anti):
  super().__init__();self.w=nn.Parameter(torch.randn(b,a//k)/math.sqrt(a));self.bias=nn.Parameter(torch.zeros(b));self.register_buffer('sign',torch.tensor([[(-1 if anti and (i&j).bit_count()%2 else 1) for j in range(k)] for i in range(b)],dtype=torch.float32),persistent=False)
 def forward(self,x):return F.linear(x,(self.sign[:,:,None]*self.w[:,None,:]).reshape(self.w.shape[0],-1),self.bias)
class Block(nn.Module):
 def __init__(self,d,k,anti):
  super().__init__();self.n=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.qkv=Linear(d,3*d,k,anti);self.o=Linear(d,d,k,anti);self.a=Linear(d,4*d,k,anti);self.b=Linear(4*d,d,k,anti)
 def forward(self,x):
  B,T,D=x.shape;q,k,v=self.qkv(self.n(x)).reshape(B,T,3,4,D//4).permute(2,0,3,1,4);x=x+self.o(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,D));return x+self.b(F.gelu(self.a(self.n2(x))))
class Model(nn.Module):
 def __init__(self,d,k,anti):
  super().__init__();self.e=nn.Embedding(256,d);self.p=nn.Parameter(torch.zeros(L,d));self.blocks=nn.Sequential(*[Block(d,k,anti) for _ in range(2)]);self.n=nn.LayerNorm(d)
 def forward(self,x):return F.linear(self.n(self.blocks(self.e(x)+self.p[:x.shape[1]])),self.e.weight)
def batch(src,g):
 i=torch.randint(len(src)-L-1,(16,),generator=g);z=src[i[:,None]+torch.arange(L+1)];return z[:,:-1],z[:,1:]
rows=[]
for name,d,k,anti in [('dense',64,1,True),('anti4',64,4,True),('sym4',64,4,False),('small',36,1,True)]:
 torch.manual_seed(42);m=Model(d,k,anti);opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(7);t=time.perf_counter()
 for step in range(250):
  x,y=batch(train,g);loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());opt.zero_grad();loss.backward();opt.step()
 m.eval();g=torch.Generator().manual_seed(99)
 with torch.no_grad():
  losses=[];acc=[]
  for _ in range(40):
   x,y=batch(val,g);z=m(x);losses.append(F.cross_entropy(z.flatten(0,1),y.flatten()).item());acc.append((z.argmax(-1)==y).float().mean().item())
 n=sum(p.numel() for p in m.parameters());l=sum(losses)/len(losses);row=[name,n,n*4,l,math.exp(l),sum(acc)/len(acc),time.perf_counter()-t];rows.append(row);print(row,flush=True);torch.save(m.state_dict(),P/(name+'.pt'))
 with open(P/'results.csv','w') as f:w=csv.writer(f);w.writerow(['model','parameters','bytes_fp32','val_loss','perplexity','accuracy','seconds']);w.writerows(rows)
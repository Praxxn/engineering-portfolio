"""Reproducible CPU-scale visual question answering demo. Synthetic data only."""
import argparse,csv,json,random,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
COLORS={'red':(224,55,70),'green':(35,180,105),'blue':(50,115,235),'yellow':(235,195,45)}
SHAPES=['circle','square','triangle']; ANSWERS=list(COLORS)+SHAPES
QUESTIONS=['What color is the shape?','What shape is shown?']
class Shapes(Dataset):
    def __init__(self,n,seed): self.n,self.seed=n,seed
    def __len__(self): return self.n
    def __getitem__(self,i):
        r=random.Random(self.seed+i); color=r.choice(list(COLORS)); shape=r.choice(SHAPES); q=r.randrange(2)
        img=Image.new('RGB',(32,32),tuple(r.randrange(15,65) for _ in range(3))); d=ImageDraw.Draw(img)
        x,y,s=r.randrange(2,9),r.randrange(2,9),r.randrange(14,23); c=COLORS[color]
        if shape=='circle': d.ellipse((x,y,x+s,y+s),fill=c)
        elif shape=='square': d.rectangle((x,y,x+s,y+s),fill=c)
        else: d.polygon([(x+s//2,y),(x,y+s),(x+s,y+s)],fill=c)
        return torch.from_numpy(np.asarray(img,dtype=np.float32).copy()/255).permute(2,0,1),torch.tensor(q),torch.tensor(ANSWERS.index(color if q==0 else shape))
class VQA(nn.Module):
    def __init__(self):
        super().__init__(); self.vision=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(512,64),nn.ReLU()); self.question=nn.Embedding(2,16); self.fusion=nn.Sequential(nn.Linear(80,64),nn.ReLU(),nn.Linear(64,7))
    def forward(self,x,q): return self.fusion(torch.cat([self.vision(x),self.question(q)],dim=1))
@torch.no_grad()
def evaluate(model,loader,ablation=None):
    model.eval(); correct=[0,0]; total=[0,0]
    for x,q,y in loader:
        p=model(torch.zeros_like(x) if ablation=='image' else x,torch.zeros_like(q) if ablation=='question' else q).argmax(1)
        for k in range(2):
            m=q==k; total[k]+=int(m.sum()); correct[k]+=int(((p==y)&m).sum())
    return {'accuracy':sum(correct)/sum(total),'color_accuracy':correct[0]/total[0],'shape_accuracy':correct[1]/total[1],'n':sum(total)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=14); ap.add_argument('--out',default='assets'); args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42); torch.set_num_threads(2)
    train=DataLoader(Shapes(1600,10000),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42)); val=DataLoader(Shapes(400,20000),batch_size=128); test=DataLoader(Shapes(600,30000),batch_size=128)
    model=VQA(); opt=torch.optim.AdamW(model.parameters(),lr=.002); loss_fn=nn.CrossEntropyLoss(); history=[]; best=-1; start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train(); total_loss=0; n=0
        for x,q,y in train:
            opt.zero_grad(); loss=loss_fn(model(x,q),y); loss.backward(); opt.step(); total_loss+=loss.item()*len(y); n+=len(y)
        score=evaluate(model,val); row={'epoch':epoch,'train_loss':total_loss/n,'val_accuracy':score['accuracy']}; history.append(row); print(row,flush=True)
        if score['accuracy']>best:
            best=score['accuracy']; torch.save({'state_dict':model.state_dict(),'epoch':epoch},out/'checkpoint.pt')
    ckpt=torch.load(out/'checkpoint.pt',weights_only=True); model.load_state_dict(ckpt['state_dict']); result={'seed':42,'train_n':1600,'val_n':400,'test_n':600,'batch_size':64,'learning_rate':.002,'optimizer':'AdamW','device':'CPU','epochs':args.epochs,'best_epoch':ckpt['epoch'],'parameter_count':sum(p.numel() for p in model.parameters()),'test':evaluate(model,test),'no_image':evaluate(model,test,'image'),'no_question':evaluate(model,test,'question'),'history':history,'elapsed_seconds':round(time.time()-start,2),'torch_version':torch.__version__}; (out/'metrics.json').write_text(json.dumps(result,indent=2))
    with (out/'training_log.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]); w.writeheader(); w.writerows(history)
    ds=Shapes(600,30000); examples=[]
    for i in range(8):
        x,q,y=ds[i]; pred=model(x[None],q[None]).argmax(1).item(); name=f'example_{i}.png'; Image.fromarray((x.permute(1,2,0).numpy()*255).round().astype('uint8')).resize((144,144),Image.Resampling.NEAREST).save(out/name); examples.append({'image':name,'question':QUESTIONS[q.item()],'target':ANSWERS[y.item()],'prediction':ANSWERS[pred]})
    (out/'examples.json').write_text(json.dumps(examples,indent=2)); print(json.dumps({k:v for k,v in result.items() if k!='history'},indent=2))
if __name__=='__main__': main()

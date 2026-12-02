from __future__ import annotations
import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from .data.dataset import FogBackgroundDataset
from .models.segformer_5ch import Segformer5Channel
from .losses import combined_loss

def _ids(manifest: Path):
    with manifest.open(encoding='utf-8') as f:
        return [r['sample_id'] for r in csv.DictReader(f) if r.get('status') == 'completed']

def _batch(ds, ids, device, size=(320, 512)):
    xs=[]; ys=[]; ws=[]
    for sid in ids:
        item=ds.load(sid); rgb=torch.from_numpy(item['image']); st=torch.from_numpy(item['structure']); dist=torch.from_numpy(item['distance']); x=torch.cat((rgb,st,dist),0).unsqueeze(0); x=F.interpolate(x,size=size,mode='bilinear',align_corners=False).squeeze(0); y=torch.from_numpy(item['label']).unsqueeze(0).unsqueeze(0).float(); w=torch.from_numpy(item['weight']).unsqueeze(0).unsqueeze(0).float(); y=F.interpolate(y,size=size,mode='nearest').squeeze(0).squeeze(0).long(); w=F.interpolate(w,size=size,mode='nearest').squeeze(0).squeeze(0); xs.append(x);ys.append(y);ws.append(w)
    return torch.stack(xs).to(device),torch.stack(ys).to(device),torch.stack(ws).to(device)

def run_smoke(args):
    torch.manual_seed(42); np.random.seed(42); random.seed(42); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ids=_ids(args.manifest); train=ids[1:]; val=ids[:1]; ds=FogBackgroundDataset(args.dataset_root, ids, samples_root=args.samples_root, config=args.config)
    model=Segformer5Channel(pretrained=True).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4); model.train(); logs=[]
    for epoch in range(args.epochs):
        order=list(train); random.shuffle(order); opt.zero_grad(set_to_none=True); epoch_losses=[]
        for start in range(0,len(order),args.batch_size):
            x,y,w=_batch(ds,order[start:start+args.batch_size],device); logits=model(x); logits=F.interpolate(logits,size=y.shape[-2:],mode='bilinear',align_corners=False); loss=combined_loss(logits,y,w)/max(1,args.accumulation); loss.backward(); epoch_losses.append(float(loss.detach().cpu()))
            if ((start//args.batch_size)+1)%max(1,args.accumulation)==0 or start+args.batch_size>=len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad(set_to_none=True)
        logs.append(float(np.mean(epoch_losses))*max(1,args.accumulation)); print(f'epoch={epoch+1} loss={logs[-1]:.6f}',flush=True)
    model.eval();
    with torch.no_grad():
        x,y,w=_batch(ds,val,device); p=torch.softmax(F.interpolate(model(x),size=y.shape[-2:],mode='bilinear',align_corners=False),1)[:,1]; print(json.dumps({'device':str(device),'train_samples':len(train),'val_samples':len(val),'losses':logs,'probability_min':float(p.min()),'probability_max':float(p.max())}))
    args.output.mkdir(parents=True,exist_ok=True); torch.save({'model':model.state_dict(),'config':args.config},args.output/'smoke_fold0.pth')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset-root',type=Path,required=True); p.add_argument('--samples-root',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--epochs',type=int,default=2); p.add_argument('--batch-size',type=int,default=2); p.add_argument('--accumulation',type=int,default=2); a=p.parse_args(); a.config={}; run_smoke(a)
if __name__=='__main__': main()

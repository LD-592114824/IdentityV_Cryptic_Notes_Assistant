from __future__ import annotations
import argparse,csv,json,random
from pathlib import Path
import cv2,numpy as np,torch
import yaml
import torch.nn.functional as F
from .data.dataset import FogBackgroundDataset
from .models.segformer_5ch import Segformer5Channel
from .losses import combined_loss
from .metrics import binary_metrics

def read_ids(manifest):
    with open(manifest,encoding='utf-8') as f:return [r['sample_id'] for r in csv.DictReader(f) if r.get('status')=='completed']
def read_folds(path):
    with open(path,encoding='utf-8') as f:return {r['sample_id']:int(r['fold']) for r in csv.DictReader(f)}
def batch(ds,ids,device,channels,size=(192,320)):
    xs=[];ys=[];ws=[]
    for sid in ids:
        a=ds.load(sid); x=torch.from_numpy(np.concatenate([a['image'],a['structure'],a['distance']],0) if channels==5 else a['image']); x=F.interpolate(x[None],size=size,mode='bilinear',align_corners=False)[0]; y=torch.from_numpy(a['label'])[None,None].float(); w=torch.from_numpy(a['weight'])[None,None].float(); y=F.interpolate(y,size=size,mode='nearest')[0,0].long(); w=F.interpolate(w,size=size,mode='nearest')[0,0]; xs.append(x);ys.append(y);ws.append(w)
    return torch.stack(xs).to(device),torch.stack(ys).to(device),torch.stack(ws).to(device)
def run_fold(args,ids,folds,fold,channels,device):
    train=[s for s in ids if folds[s]!=fold]; val=[s for s in ids if folds[s]==fold]; ds=FogBackgroundDataset(args.dataset_root,ids,samples_root=args.samples_root,config=args.config)
    model=Segformer5Channel(pretrained=True,input_channels=channels).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4); best=None; best_loss=1e9
    for epoch in range(args.epochs):
        model.train(); order=train[:]; random.shuffle(order); losses=[]
        for start in range(0,len(order),args.batch_size):
            x,y,w=batch(ds,order[start:start+args.batch_size],device,channels); opt.zero_grad(set_to_none=True); logits=F.interpolate(model(x),size=y.shape[-2:],mode='bilinear',align_corners=False); loss=combined_loss(logits,y,w); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(float(loss.detach().cpu()))
        mean=float(np.mean(losses)); print(f'channels={channels} fold={fold} epoch={epoch+1}/{args.epochs} loss={mean:.6f}',flush=True)
        if mean<best_loss: best_loss=mean; best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best); model.eval(); fold_metrics=[]
    outdir=args.output/f'channels_{channels}'/f'fold_{fold}'; outdir.mkdir(parents=True,exist_ok=True); torch.save({'model':model.state_dict(),'channels':channels},outdir/'best.pth')
    with torch.no_grad():
        for sid in val:
            x,y,w=batch(ds,[sid],device,channels); p=torch.softmax(F.interpolate(model(x),size=y.shape[-2:],mode='bilinear',align_corners=False),1)[0,1].cpu().numpy(); yy=y[0].cpu().numpy(); ww=w[0].cpu().numpy(); m=binary_metrics(p,yy,ww>0,0.95); m['sample_id']=sid; fold_metrics.append(m); np.save(args.output/f'channels_{channels}'/f'{sid}_oof_probability.npy',p)
    return fold_metrics
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--samples-root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--folds',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--config',type=Path,default=Path('config.yaml'));p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=2);a=p.parse_args(); a.config=yaml.safe_load(a.config.read_text(encoding='utf-8')); ids=read_ids(a.manifest); folds=read_folds(a.folds); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); a.output.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for channels in (3,5):
        for fold in range(5): all_rows.extend([{**row,'channels':channels,'fold':fold} for row in run_fold(a,ids,folds,fold,channels,device)])
    with (a.output/'fold_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        keys=['channels','fold','sample_id','bg_precision','bg_recall','fog_to_bg_fpr','tp','fp','fn']; w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(all_rows)
    (a.output/'run_metadata.json').write_text(json.dumps({'samples':len(ids),'folds':5,'epochs':a.epochs,'device':str(device),'cuda':torch.cuda.is_available(),'models':[3,5]},indent=2),encoding='utf-8')
if __name__=='__main__':main()

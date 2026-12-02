"""Train a single-class YOLO11n in an isolated environment; never change runtime config."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('D:/IVH/training_runs/entrance_yolo_20261105'))
    parser.add_argument('--epochs',type=int,default=45)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--name',default='yolo11n')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--lr',type=float,default=.001)
    args=parser.parse_args();root=args.root.resolve()
    os.environ['YOLO_CONFIG_DIR']=str(root/'ultralytics_settings')
    os.environ['YOLO_AUTOINSTALL']='False'
    from ultralytics import YOLO, settings
    import ultralytics,torch
    settings.update({k:False for k in ('sync','wandb','mlflow','clearml','comet','tensorboard') if k in settings})
    torch.set_num_threads(4)
    source=args.weights or Path(__file__).resolve().parents[2]/'game_map_localizer/yolo11n.pt'
    model=YOLO(str(source))
    (root/f'training_environment_{args.name}.json').write_text(json.dumps(dict(ultralytics=ultralytics.__version__,torch=torch.__version__,
        device=torch.cuda.get_device_name(0),pretrained=str(source)),indent=2),encoding='utf-8')
    model.train(data=str(args.data or root/'dataset/data.yaml'),epochs=args.epochs,imgsz=640,batch=args.batch,device=0,
                workers=2,project=str(root),name=args.name,exist_ok=False,pretrained=True,
                patience=12,optimizer='AdamW',lr0=args.lr,cos_lr=True,warmup_epochs=2,
                close_mosaic=0,mosaic=0.,mixup=0.,copy_paste=0.,fliplr=0.,flipud=0.,
                degrees=0.,translate=.05,scale=.15,hsv_h=.008,hsv_s=.1,hsv_v=.15,
                plots=True,seed=20261105,cache=False,amp=True,save=True,verbose=False)


if __name__=='__main__':main()

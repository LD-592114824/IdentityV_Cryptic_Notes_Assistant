from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path
import cv2, numpy as np

def main() -> int:
    p=argparse.ArgumentParser(); p.add_argument('--dataset-root',type=Path,required=True); p.add_argument('--samples-root',type=Path,required=True); p.add_argument('--reports',type=Path,required=True); args=p.parse_args()
    args.reports.mkdir(parents=True,exist_ok=True); rows=[]; warnings=[]
    for meta_path in sorted((args.dataset_root/'metadata').glob('*_meta.json')):
        meta=json.loads(meta_path.read_text(encoding='utf-8')); sid=str(meta.get('sample_id',meta_path.stem.replace('_meta',''))); status=str(meta.get('status','unlabelled'))
        sample=args.samples_root/sid; image_path=sample/'roi.png'; label_path=args.dataset_root/'labels'/f'{sid}_label.png'; weight_path=args.dataset_root/'weights'/f'{sid}_weight.png'; prob_path=args.dataset_root/'probabilities'/f'{sid}_probability.npy'; structure_path=args.dataset_root/'masks'/'structure'/f'{sid}.png'; ignore_path=args.dataset_root/'masks'/'ignore'/f'{sid}.png'
        image=cv2.imread(str(image_path),cv2.IMREAD_COLOR); label=cv2.imread(str(label_path),cv2.IMREAD_GRAYSCALE); weight=cv2.imread(str(weight_path),cv2.IMREAD_GRAYSCALE); structure=cv2.imread(str(structure_path),cv2.IMREAD_GRAYSCALE); ignore=cv2.imread(str(ignore_path),cv2.IMREAD_GRAYSCALE)
        if image is None or label is None or weight is None: warnings.append(f'{sid}: missing image/label/weight'); continue
        shape=image.shape[:2]; valid=label!=255; hard=valid&(weight>0); fog=hard&(label==0); bg=hard&(label==1)
        if label.shape!=shape or weight.shape!=shape: warnings.append(f'{sid}: label/weight shape mismatch')
        if structure is not None and structure.shape==shape and np.any(((label==0)|(label==1))&(structure>0)): warnings.append(f'{sid}: manual semantic label overlaps structure')
        group=re.sub(r'^(\d{8}_\d{6})_\d+_',r'\1_',sid)
        map_match=re.search(r'((?:nightmare_)?(?:map_)?\d+)_((?:b1|1st|2nd))$',sid); map_id=map_match.group(1) if map_match else 'unknown'; floor=map_match.group(2) if map_match else 'unknown'
        rows.append({'sample_id':sid,'status':status,'image_path':str(image_path),'label_path':str(label_path),'weight_path':str(weight_path),'structure_path':str(structure_path),'ignore_path':str(ignore_path),'width':shape[1],'height':shape[0],'valid_pixel_count':int(np.count_nonzero(hard)),'fog_pixel_count':int(np.count_nonzero(fog)),'bg_pixel_count':int(np.count_nonzero(bg)),'ignore_pixel_count':int(np.count_nonzero(label==255)),'fog_fraction':float(np.count_nonzero(fog)/max(1,np.count_nonzero(hard))),'bg_fraction':float(np.count_nonzero(bg)/max(1,np.count_nonzero(hard))),'map_id':map_id,'floor':floor,'group_id':group})
    with (args.reports/'dataset_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['sample_id']); writer.writeheader(); writer.writerows(rows)
    completed=[r for r in rows if r['status']=='completed']; report=f'''# Dataset Audit\n\n- Completed samples: **{len(completed)}**\n- Total metadata records: **{len(rows)}**\n- Maps: **{len(set(r['map_id'] for r in completed))}**\n- Warnings: **{len(warnings)}**\n\nThe loader uses only hard labels (`label != 255` and `weight > 0`). Transition/Ignore and structure-overlap pixels are excluded from loss.\n\n## Warnings\n\n'''+'\n'.join(f'- {w}' for w in warnings)
    (args.reports/'dataset_audit_52.md').write_text(report,encoding='utf-8'); return 0
if __name__=='__main__': raise SystemExit(main())

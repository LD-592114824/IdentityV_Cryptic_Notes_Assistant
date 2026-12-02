"""Freeze the offline implementation, then check extra captures/resolutions."""
import hashlib
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import offline_phosphorosis_wide_region as experiment


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse-existing',action='store_true',help='Finish report generation from completed same-version cases')
    args=parser.parse_args()
    cv2.setNumThreads(4)
    implementation=Path(experiment.__file__)
    frozen_hash=hashlib.sha256(implementation.read_bytes()).hexdigest()
    engine=experiment.JointMatcher(experiment.ROOT,'nightmare')
    rows=[]
    def run(name,path,**kwargs):
        existing=experiment.OUT/name/'result.json'
        if args.reuse_existing and existing.exists():
            return json.loads(existing.read_text(encoding='utf-8'))
        return experiment.run_case(name,path,engine,**kwargs)
    primary=json.loads((experiment.OUT/'report_extended.json').read_text(encoding='utf-8'))
    for scale in (.75,.5):
        for name,path,expected in (
            ('230910',experiment.DEBUG/'20261105_230910_124140_nightmare_43ce9b/input_roi.png',None),
            ('nightmare12_b1',experiment.FIXTURES/'nightmare12_b1.png',{'map_id':'12','floor':-1,'pose':[236.38,316.56]}),
            ('nightmare12_b2',experiment.FIXTURES/'nightmare12_b2.png',{'map_id':'12','floor':-2,'pose':[-5.4,74.63]})):
            rows.append(run(f'{name}_scale_{scale}',path,scale=scale,expected=expected))
    # These three captures were not used while choosing this experiment's rules.
    # They are still correlated frames of the same session, not independent maps.
    for path in sorted(experiment.DEBUG.glob('20261105_2308*/input_roi.png')):
        rows.append(run('frozen_'+path.parent.name,path))
    checks=[]
    all_rows=primary['cases']+rows
    for row in all_rows:
        mask_path=experiment.OUT/row['name']/'crop_mask.png'
        mask=cv2.imdecode(np.fromfile(mask_path,np.uint8),0)
        processor=experiment.production.GamePreprocessor(experiment.ROOT)
        # Production applies static exclusions in reference pixels and then
        # scales masks back, so reproduce that coordinate convention exactly.
        normal_h=round(mask.shape[0]/row['scale']);normal_w=round(mask.shape[1]/row['scale'])
        ignored=processor.static_mask((normal_h,normal_w),processor.config)
        ignored=cv2.resize(ignored,(mask.shape[1],mask.shape[0]),interpolation=cv2.INTER_NEAREST)
        # Pixel rounding at the scaled boundary has a one-pixel tolerance.
        bottom_start=min(mask.shape[0],round(normal_h*.86*row['scale'])+2)
        bottom=np.zeros_like(ignored);bottom[bottom_start:]=255
        ignored &= bottom
        leaked=int(np.count_nonzero(mask[ignored>0]))
        checks.append(dict(name=row['name'],check='bottom_14_percent_remains_excluded',passed=leaked==0,leaked_pixels=leaked))
        if row['expected']:
            best=row['new_candidates'][0] if row['new_candidates'] else None
            expected=row['expected'];scale=row['scale']
            error=None if not best else [best['tx']-expected['pose'][0]*scale,best['ty']-expected['pose'][1]*scale]
            ok=bool(best and best['map_id']==expected['map_id'] and best['floor']==expected['floor'] and max(abs(v) for v in error)<3)
            checks.append(dict(name=row['name'],check='known_map_and_pose_under_3px',passed=ok,error=error))
        if row['negative']:
            checks.append(dict(name=row['name'],check='no_accepted_map',passed=bool(row['new_reason'])))
        if 'wide_interior_sample' in row:
            checks.append(dict(name=row['name'],check='wide_sample_retained_over_98_percent',passed=row['wide_interior_sample']['new']>.98,value=row['wide_interior_sample']['new']))
    # Small manually selected clear interiors/backgrounds, never algorithm input.
    annotations={
        '230910_development':dict(narrow=[(610,740,28,80),(635,878,15,15)],
            background=[(760,610,180,50),(1000,700,150,250),(730,1010,200,70)]),
        'nightmare12_b1':dict(narrow=[(568,526,40,20),(329,750,12,12),(350,1040,12,12)],
            background=[(850,600,150,300),(500,660,150,100),(800,1040,100,100)]),
        'nightmare12_b2':dict(narrow=[(560,368,50,20),(365,560,20,25),(246,700,20,35),(242,965,20,25)],
            wide=[(425,1085,30,40),(820,1110,30,30)],
            background=[(560,630,200,300),(1000,700,150,200),(520,1020,150,50)])}
    pixel_samples=[]
    lookup={r['name']:r for r in primary['cases']}
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for name,groups in annotations.items():
        folder=experiment.OUT/name
        old=cv2.imdecode(np.fromfile(folder/'old_corridor.png',np.uint8),0)
        strong=cv2.imdecode(np.fromfile(folder/'strong_corridor.png',np.uint8),0)
        weak=cv2.imdecode(np.fromfile(folder/'weak_corridor.png',np.uint8),0)
        image=experiment.imread_unicode(Path(lookup[name]['path']))
        display=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(display)
        for group,rects in groups.items():
            selected=np.zeros(old.shape,np.uint8)
            for i,(x,y,w,h) in enumerate(rects):
                selected[y:y+h,x:x+w]=255
                color='#ff7777' if group=='background' else '#55ff88'
                draw.rectangle((x,y,x+w-1,y+h-1),outline=color,width=2)
                draw.text((x,y-23),f'{group}{i+1}',fill=color,font=font)
            region=selected>0
            pixel_samples.append(dict(name=name,kind=group,pixels=int(region.sum()),old_fraction=float(np.mean(old[region]>0)),new_fraction=float(np.mean((strong|weak)[region]>0))))
        display.save(folder/'evaluation_regions.png')
    assert frozen_hash==hashlib.sha256(implementation.read_bytes()).hexdigest()
    for path,digest in primary['production_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    report=dict(frozen_implementation_sha256=frozen_hash,production_unchanged=True,
        annotation_note='Hand-selected pixel regions for local inspection only, not complete segmentation ground truth; never fed into the algorithm.',
        annotations=annotations,pixel_samples=pixel_samples,checks=checks,extra_cases=rows,
        passed=sum(c['passed'] for c in checks),failed=sum(not c['passed'] for c in checks))
    (experiment.OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=report['passed'],failed=report['failed'],pixel_samples=pixel_samples),ensure_ascii=False),flush=True)


if __name__=='__main__':main()

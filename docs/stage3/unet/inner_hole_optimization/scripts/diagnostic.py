"""Read the frozen Val80 failure scope and export aligned hole evidence."""
import argparse
from pathlib import Path
import cv2
import numpy as np

from inner_hole import HERE, ROOT, BOX, binary, predict, rasterize, shape_features
from development import PREVIOUS, grade, hardware, load, save, sha, table
from develop import read_csv
from src.improvements.unet_system_ablation import Timing
from src.models.baseline1.features import load_image_bgr
from src.evaluator import iou

PRIOR=ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8/frozen_yolo.json'
VAL=ROOT/'datasets/mechanical_components_v2/public/validation/images'


def put(path,image):
    ok,data=cv2.imencode(path.suffix,image)
    assert ok
    data.tofile(str(path))


def diagnose(run_id):
    out=HERE/'results'/run_id
    freeze=load(out/'freeze.json')
    study,_=hardware()
    snapshots={r['image_id']:r['objects'] for r in load(PRIOR)}
    prior={r['image_id']:r for r in read_csv(PREVIOUS/'val80/nine_case_comparison.csv')}
    names=[n for n,r in prior.items() if r['new_gate']=='GATE:RASTER_ENVELOPE:child_fraction']
    assert len(names)==6
    evidence=[]
    for name in names:
        objects=snapshots[name]
        obj,=[x for x in objects if x['class_id']==5]
        img=VAL/name
        frame=load_image_bgr(str(img))
        directory=out/'diagnostics'/Path(name).stem
        directory.mkdir(parents=True,exist_ok=True)
        label=ROOT/'geometry_oracle_15JSON'/Path(name).with_suffix('.json')
        d=load(label)
        assert frame.shape[1::-1]==(d['imageWidth'],d['imageHeight']) and Path(d['imagePath']).name==name
        polygons={s['label']:s['points'] for s in d['shapes'] if s['shape_type']=='polygon' and s['label'].startswith('washer_')}
        assert set(polygons)=={'washer_outer','washer_inner'}
        cache={mode:predict(study,frame,obj,side,enhancement) for mode,side,enhancement in
               [('base',192,False),('clahe',192,True),('hi',256,False)]}
        for mode,(_,p,_,_) in cache.items():
            put(directory/f'{mode}_probability.png',(np.clip(p[1],0,1)*65535).astype(np.uint16))
        roi0=cache['base'][0]
        crop=frame[roi0.top:roi0.top+roi0.height,roi0.left:roi0.left+roi0.width]
        fixed=rasterize({'family':'legal_washer','polygons':polygons},roi0)
        put(directory/'original_roi.jpg',crop)
        overview=cv2.resize(frame,(756,1008),interpolation=cv2.INTER_AREA)
        bounds=np.rint(np.array([obj[k] for k in BOX]).reshape(2,2)/4).astype(int)
        cv2.rectangle(overview,tuple(bounds[0]),tuple(bounds[1]),(55,220,55),2)
        put(directory/'original_view_and_yolo.jpg',overview)
        for method,(variant,t,clean) in freeze['parameters'].items():
            roi,p,_,_=cache[variant]
            v=binary(roi,p,t,clean)
            gt=rasterize({'family':'legal_washer','polygons':polygons},roi)
            m=grade(v,gt)
            why,quality=shape_features(frame,roi,v[0],v[1],obj,objects,freeze['old_limits'])
            board=crop.copy()
            for masks,colors in [(gt,((40,220,75),(30,140,60))),(v,((230,90,50),(225,170,20)))]:
                for mask,color in zip(masks,colors,strict=True):
                    lines,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(board,lines,-1,color,3)
            put(directory/(method+'_overlay.jpg'),board)
            put(directory/(method+'_hole.png'),v[1]*255)
            if method=='H0':
                put(directory/'manual_outer.png',fixed[0]*255)
                put(directory/'manual_inner.png',fixed[1]*255)
                put(directory/'H0_outer.png',v[0]*255)
                def center(mask):
                    y,x=np.where(mask)
                    return [float(x.mean()),float(y.mean())] if len(x) else None
                q=quality|{'reference_area_ratio':float(fixed[1].sum()/fixed[0].sum()),
                           'centroid_error_px':float(np.linalg.norm(np.subtract(center(v[1]),center(gt[1]))))}
            else:
                q=quality
            evidence.append(dict(image_id=name,method=method,structural=why or 'PASS',image_sha256=sha(img),
                                 annotation_sha256=sha(label),**m,**q))
        save(directory/'source.json',dict(orig_rgb=img.relative_to(ROOT).as_posix(),sha256=sha(img),yolo_box=obj))
    table(out/'six_val80_diagnostics.csv',evidence)
    name='H018.jpg'
    raw=snapshots[name]
    frame=load_image_bgr(str(VAL/name))
    washer,=[o for o in raw if o['class_id']==5]
    screw=next(o for o in raw if o['detection_id']==0)
    masks=study.predict_masks(frame,[washer,screw],Timing())
    global_masks=[]
    image=cv2.resize(frame,(756,1008),interpolation=cv2.INTER_AREA)
    for obj,(roi,outer,child),color in zip((washer,screw),masks,((30,210,100),(230,130,40)),strict=True):
        canvas=np.zeros(frame.shape[:2],np.uint8)
        canvas[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]=outer
        global_masks.append(canvas)
        thin=cv2.resize(canvas,(756,1008),interpolation=cv2.INTER_NEAREST)
        contours,_=cv2.findContours(thin,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image,contours,-1,color,2)
    table(out/'h018_ownership.csv',[dict(image_id=name,washer_id=washer['detection_id'],screw_id=screw['detection_id'],
        bbox_iou=iou([washer[k] for k in BOX],[screw[k] for k in BOX]),
        predicted_mask_overlap_px=int((global_masks[0]&global_masks[1]).sum()),
        washer_components=cv2.connectedComponents(global_masks[0],connectivity=8)[0]-1,
        screw_components=cv2.connectedComponents(global_masks[1],connectivity=8)[0]-1,
        bbox_washer=str([washer[k] for k in BOX]),bbox_screw=str([screw[k] for k in BOX]),
        original=prior[name]['final'],gate=prior[name]['new_gate'])])
    put(out/'H018_independent_masks.jpg',image)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    diagnose(parser.parse_args().run_id)

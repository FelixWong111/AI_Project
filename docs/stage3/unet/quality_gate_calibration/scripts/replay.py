"""A/B replay using only the new calibrated gate and the prior native recovery adapter."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from quality import HERE, ROOT, quality_gate, metrics, local_box, rasterize
from develop import table, load, sha, save
import compare_abc as previous
import recovery
import src.improvements.unet_system_ablation as ablation
from scripts.stage3.evaluate_geometry_oracle import bind
from src.stage3.unet.dataset import Roi

MODES=('A','B')


def calibrated_variant(study,frame,raw,counts,original,baseline,capture,mode,frozen):
    if mode not in MODES:
        return original,capture,[],{},dict.fromkeys(previous.PHASES,0.)
    measured_ms=0.
    checked_ms=0.

    def timed(fn):
        def inner(*args,**kwargs):
            nonlocal measured_ms
            start=perf_counter()
            try:
                return fn(*args,**kwargs)
            finally:
                measured_ms+=(perf_counter()-start)*1000
        return inner

    analyzer=bind(ablation.analyze_masks,measure=timed(ablation.measure))
    geometric=bind(recovery.geometry_evidence,analyze_masks=analyzer,
                   screw_exterior=timed(recovery.screw_exterior))

    def check(native,image,masks,obj,peers,settings,network,old):
        nonlocal checked_ms
        l=perf_counter()
        roi,outer,child=masks
        expect=Roi.from_box([obj[k] for k in recovery.BOX],image.shape[1::-1],network['side'],network['padding'])
        if roi!=expect or outer.shape!=(roi.height,roi.width) or child.shape!=outer.shape:
            return recovery.Evidence('GATE:ROI_COORDINATE_MISMATCH')
        values=metrics(outer,child,local_box(obj,roi),obj['class_id'])
        limits=frozen['limits'].get(str(obj['class_id']))
        reason='INSUFFICIENT_CALIBRATION_DATA' if not limits else quality_gate(roi,outer,child,obj,peers,limits,values)
        checked_ms+=(perf_counter()-l)*1000
        if reason:
            return recovery.Evidence('GATE:'+reason,shape_features=values)
        result=geometric(native,image,masks,obj,peers,settings,network,old)
        result.shape_features=values
        return result

    adapter=bind(previous.run_variant,geometry_evidence=check)
    orig=frozen['old_geometry']
    geometry=orig|dict(shape={cid:{} for cid in orig['shape']})
    result,new,events,masks,phase=adapter(study,frame,raw,counts,original,baseline,capture,mode,geometry)
    phase.update(mask_gate_ms=checked_ms,dimension_compute_ms=measured_ms,
                 contour_and_quality_ms=max(0.,phase['unet_geometry_ms']-measured_ms))
    return result,new,events,masks,phase


def overlay_scene(folder,frame,raw,original,results,stages):
    folder.mkdir(parents=True)
    h,w=frame.shape[:2]
    shape=original.mask.shape
    size=shape[::-1]
    scale=np.asarray(size)/[w,h]
    base=cv2.resize(frame,size,interpolation=cv2.INTER_AREA)
    boxed=base.copy()
    for o in raw['objects']:
        a,b=np.rint(np.array([o[k] for k in recovery.BOX]).reshape(2,2)*scale).astype(int)
        cv2.rectangle(boxed,tuple(a),tuple(b),(70,215,60),2)
        cv2.putText(boxed,f"{o['detection_id']}:ID{o['class_id']}",tuple(a+[0,-4]),cv2.FONT_HERSHEY_SIMPLEX,.5,(70,205,60),1)
    prediction=boxed.copy()
    for parts,_ in results['B'][3].values():
        roi,outer,hole=parts
        canvas=np.zeros((h,w),np.uint8)
        canvas[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]=outer+hole
        raster=cv2.resize(canvas,size,interpolation=cv2.INTER_NEAREST)
        prediction=previous.patch(previous.patch(prediction,raster==1,(50,210,55)),raster==2,(235,100,60))
    panels=[('Original',base),('Frozen YOLO',boxed),('U-Net metal / hole',prediction)]
    for mode in MODES:
        result,capture,*_=results[mode]
        support=np.zeros(shape,np.uint8)
        for raster in capture.expanded.values():
            support|=raster
        panels.extend([(f"{mode} support",previous.patch(boxed,support,(65,190,50))),
                       (f"{mode} residual · {result['status']}",previous.patch(boxed,capture.residual,(45,55,245)))])
    panels.append(('B final',boxed))
    oracle=ROOT/'geometry_oracle_15JSON'/(folder.name+'.json')
    doc=load(oracle)
    assert (doc['imageWidth'],doc['imageHeight'])==(w,h) and Path(doc['imagePath']).stem==folder.name
    annotations={o['label']:o['points'] for o in doc['shapes']
                 if o['label'] in ('washer_outer','washer_inner') and o['shape_type']=='polygon'}
    manual,restored=boxed.copy(),boxed.copy()
    for idx,(parts,e) in results['B'][3].items():
        obj=next(o for o in raw['objects'] if o['detection_id']==idx)
        if obj['class_id']!=5:
            continue
        roi,outer,inner=parts
        paired=len(annotations)==2
        details=dict(paired_manual_polygon=paired,detector_id=idx,annotation_sha256=sha(oracle) if paired else None)
        if paired:
            for poly in annotations.values():
                cv2.polylines(manual,[np.rint(np.array(poly)*scale).astype(np.int32)],True,(50,220,80),2)
            a,b=rasterize({'family':'legal_washer','polygons':annotations},roi)
            canvas=np.zeros((h,w),np.uint8)
            canvas[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]=a+b
            raster=cv2.resize(canvas,size,interpolation=cv2.INTER_NEAREST)
            restored=previous.patch(previous.patch(restored,raster==1,(50,210,55)),raster==2,(235,100,60))
            details['manual_raster_metrics']=metrics(a,b,local_box(obj,roi),5)
            details['unet_metrics']=metrics(outer,inner,local_box(obj,roi),5)
        save(folder/'manual_audit.json',details)
    panels=panels[:7]+[('Raw manual polygon' if len(annotations)==2 else 'No washer polygon',manual),
                       ('Manual via same ROI' if len(annotations)==2 else 'Manual mask unavailable',restored)]
    cells=[]
    for title,b in panels:
        image=cv2.resize(b,(330,440),interpolation=cv2.INTER_AREA)
        cv2.rectangle(image,(0,0),(329,28),(27,31,34),-1)
        cv2.putText(image,title,(6,19),cv2.FONT_HERSHEY_SIMPLEX,.51,(245,245,245),1)
        cells.append(image)
    board=np.vstack([np.hstack(cells[i:i+3]) for i in (0,3,6)])
    ok,buff=cv2.imencode('.jpg',board,[cv2.IMWRITE_JPEG_QUALITY,94])
    assert ok
    buff.tofile(str(folder/'comparison.jpg'))


def main(run_id):
    base=HERE/'results'/run_id
    frozen=load(base/'freeze.json')
    assert all(sha(ROOT/k)==v for k,v in frozen['inputs'].items())
    v=frozen['validation']
    assert len(frozen['limits'])==4 and v['validation_legal_matched']>0 and v['challenges']>0
    assert v['unblocked_challenges']==0, 'Safety challenges prevented Val80 replay'

    def load_compatible(path):
        if Path(path)==base/'freeze.json':
            return frozen|{'input_sha256':frozen['inputs']}
        return load(path)

    score=bind(previous.scoring,MODES=MODES,write_csv=table)
    experiment=bind(previous.val,HERE=HERE,MODES=MODES,load=load_compatible,run_variant=calibrated_variant,
                    overlay_scene=overlay_scene,scoring=score,write_csv=table)
    experiment(run_id)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    main(args.run_id)

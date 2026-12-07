"""Extract one common frozen mask per admitted development target."""
import argparse
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT))
from geometry import D,I,L,O,entry,ellipse_candidates,screw_candidates
from scripts.stage3.evaluate_geometry_oracle import load,read_csv,save,sha
from scripts.stage3.oracle_contours import measure
from scripts.stage3.unet.evaluate_system_ablation import SETTINGS,protect
from src.improvements.unet_system_ablation import BOX,SystemAblation,Timing,analyze_masks
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import load_backend
from src.stage3.unet.metrics import measure_mask

HERE=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/stage3/unet/dataset_v002'
SOURCES=ROOT/'outputs/stage3/unet/interval_feasibility/20261206T065511406031Z/development.json'
EDGE=ROOT/'config/improvements/s2_screw_refinement.json'
CONF=HERE/'configs/experiment_protocol.json'


def image_out(path,frame):
    success,content=cv2.imencode('.png',frame)
    if not success:
        raise RuntimeError(path)
    content.tofile(str(path))


def outline_overlay(image, masks, contours, roi, baseline, options):
    canvas=image[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width].copy()
    for i, (mask, gt) in enumerate(zip(masks,contours)):
        cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas,cs,-1,((30,160,245),(160,95,250))[i],2)
        cv2.polylines(canvas,[np.rint(gt-[roi.left,roi.top]).astype(np.int32)],True,(65,220,70),2)
    lines=[(r.get('line'),(30,160,245)) for r in baseline.values()]
    for opt in ('S1-A-edge','S2-C-crest'):
        r=options.get('S1' if opt.startswith('S1') else 'S2',{}).get(opt,{})
        lines.append((r.get('line'),(240,55,175)))
    for line,color in lines:
        if line:
            a,b=np.rint(line).astype(int)
            cv2.line(canvas,tuple(a),tuple(b),color,3,cv2.LINE_AA)
    return canvas


def execute(out):
    out.mkdir(parents=True,exist_ok=False)
    (out/'overlays'/'screw').mkdir(parents=True)
    (out/'overlays'/'washer').mkdir()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    status=load(SETTINGS)
    checkpoint=ROOT/status['checkpoint']
    assert sha(checkpoint)==status['checkpoint_sha256']
    before=protect(checkpoint)
    native=load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    study=SystemAblation(native,checkpoint,status)
    prior={r['image_id']:r for r in load(SOURCES)}
    params=load(CONF)
    edges=load(EDGE)
    train={r['instance_id'] for r in read_csv(DATA/'splits/split_v002/train.csv')}
    scope=[r for r in load(DATA/'accepted/instances.json') if r['physical_object_id']!='UNKNOWN']
    assert len(scope)==32 and all(r['instance_id'] in train for r in scope)
    assert len({r['source_sha256'] for r in scope})==32
    cache={}
    records=[]
    provenance=dict(protected=before,config_sha256=sha(CONF),edge_config_sha256=sha(EDGE),
                    source_cache_sha256=sha(SOURCES),weight_sha256=sha(checkpoint),
                    scale=native.calibration['px_per_mm'],device=torch.cuda.get_device_name(),
                    software={'opencv':cv2.__version__,'torch':str(torch.__version__)})
    for x in scope:
        n=x['image_id']
        y=prior[n]
        path=(ROOT/y['image_path']).resolve()
        assert path.parent==ROOT/'datasets/mechanical_components_v2/size_special/development'
        assert y['image_path']==x['original_image_path'] and sha(path)==x['source_sha256']
        assert y['specimen']==x['physical_object_id'] and y['truth_id']==x['class_id']
        washer=x['family'].endswith('washer')
        keys=('W1','W2') if washer else ('S1','S2')
        dims=(O,I) if washer else (L,D)
        labels=('washer_outer','washer_inner') if washer else ('screw_outer','screw_shaft')
        assert set(labels)==set(x['polygons'])
        polygons=[np.array(x['polygons'][k],float) for k in labels]
        ref,_=measure(*polygons,provenance['scale'],washer,{})
        oracle={k:v['mm_estimate'] for k,v in ref['dimensions'].items()} if ref['status']=='MEASURED_CANDIDATE' else {}
        base={}
        candidates={}
        metrics={}
        diagnostics={}
        signature=None
        actual=None
        if y['box']:
            img=load_image_bgr(str(path))
            obj=dict(zip(BOX,y['box']),class_id=y['family'],detection_id=0)
            (roi,outer,child),=study.predict_masks(img,[obj],Timing())
            packed=np.packbits(np.stack((outer,child)),axis=None)
            signature=hashlib.sha256(packed.tobytes()).hexdigest()
            cache[Path(n).stem+'_packbits']=packed
            cache[Path(n).stem+'_shape']=np.array([2,*outer.shape])
            measurement=analyze_masks(roi,outer,child,obj,provenance['scale'],status,
                                       native.selection['selected']['5' if washer else '1']['parameters'],True)
            actual=measurement.measurement
            if actual and actual['status']=='MEASURED_CANDIDATE' and not measurement.size_reason:
                for key,d in zip(keys,dims):
                    v=actual['dimensions'][d]['mm_estimate']
                    expected=y['methods']['unet']['dimensions'][d]['mm_estimate']
                    assert abs(v-expected)<1e-4,(n,d,v,expected)
                    base[key]=entry(v,line=actual['dimensions'][d]['line_xy'])
                if washer:
                    candidates,diagnostics=ellipse_candidates(actual)
                else:
                    crop=img[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width]
                    candidates,diagnostics=screw_candidates(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),roi,outer,child,
                        actual,provenance['scale'],params,edges)
            else:
                actual=None
                assert y['methods']['unet']['status']!='MEASURED_CANDIDATE'
            for key,m,poly in zip(keys,(outer,child),polygons):
                truth=np.zeros(m.shape,np.uint8)
                cv2.fillPoly(truth,[np.rint((poly-[roi.left,roi.top])*16).astype(np.int32)],1,shift=4)
                metrics[key]=measure_mask(m,truth)
            board=outline_overlay(img,(outer,child),polygons,roi,base,candidates)
            image_out(out/'overlays'/('washer' if washer else 'screw')/(Path(n).stem+'.png'),board)
        else:
            assert y['methods']['unet']['status']!='MEASURED_CANDIDATE'
        if not base:
            base={k:entry(status='UNMEASURABLE',reason=y['methods']['unet']['reason']) for k in keys}
            candidates={k:{} for k in keys}
        records.append(dict(image=n,path=y['image_path'],instance=x['instance_id'],scene=x['scene_group'],specimen=y['specimen'],
                            cid=str(y['truth_id']),roi_route=y['roi_route'],sha=x['source_sha256'],
                            c0=base,candidates=candidates,polygon=oracle,quality=(actual or {}).get('diagnostics',{}),
                            mask_sha256=signature,mask_metrics=metrics,geometry=diagnostics,polygon_reason=ref.get('reason')))
    save(out/'measurements_cache.json',records)
    np.savez_compressed(out/'frozen_masks.npz',**cache)
    save(out/'provenance.json',provenance)
    assert protect(checkpoint)==before and sha(checkpoint)==status['checkpoint_sha256']
    print(f'{len(records)} targets / {len(cache)//2} masks, C0 cache parity passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    assert a.run_id.isascii() and a.run_id.replace('-','').isalnum()
    execute(HERE/'runs'/a.run_id)

"""Compare Oracle Box and frozen YOLO Box on the same internal validation instances."""
import argparse
from dataclasses import asdict
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.stage3.unet.train import load_checkpoint, load_rows
from src.stage3.unet import annotations as db
from src.stage3.unet.dataset import normalized, prepare
from src.stage3.unet.metrics import measure_mask, projected_dimensions
from src.stage3.unet.model import masks_from_logits
from src.evaluator import iou


def yolo_boxes(rows, *, detector_audit=None, frozen_geometry=False):
    from src.p07_bridge import load_backend
    from src.models.baseline1.features import load_image_bgr

    adapter=load_backend('real','baseline3',db.read_json(db.ROOT/'config/p07.json'))
    detector=adapter.native.detector
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['image_id']].append(r)
    matches={}
    audit={}
    for image_id,group in grouped.items():
        frame=load_image_bgr(str(db.ROOT/group[0]['original_image_path']))
        order={str(k):1 for k in range(1,6)}
        raw=detector.infer(frame,order)
        objects=raw['objects']
        boxes=[[o[k] for k in ('xmin','ymin','xmax','ymax')] for o in objects]
        overlaps=np.zeros((len(group),len(boxes)))
        for i,r in enumerate(group):
            for j,(o,box) in enumerate(zip(objects,boxes)):
                if o['class_id']==r['class_id']:
                    overlaps[i,j]=iou(r['bbox'],box)
        scores=np.where(overlaps>=.5,overlaps,0)
        for i,j in zip(*linear_sum_assignment(-scores)):
            if scores[i,j]>0:
                matches[group[i]['instance_id']]=boxes[j]
                audit[group[i]['instance_id']]=dict(iou=float(overlaps[i,j]),detection_id=objects[j]['detection_id'],
                    raw_detector_class_id=objects[j]['class_id'],score=objects[j]['score'],box=boxes[j])
        if detector_audit is not None:
            statuses={}
            for i,r in enumerate(group):
                key=r['instance_id']
                any_overlap=max((iou(r['bbox'],box) for box in boxes),default=0.0)
                statuses[key]='MATCHED' if key in matches else (
                    'NO_LOCALIZED_DETECTION' if any_overlap<.5 else 'CLASS_OR_ASSIGNMENT_MISMATCH')
            details=dict(raw_detection_count=len(objects),statuses=statuses,objects=objects)
            if frozen_geometry:
                result=adapter.native.process_observations(frame,raw,order)
                details['frozen_dimensions']={str(o['detection_id']):o.get('size_evidence',{}) for o in result['objects']}
            detector_audit[image_id]=details
    return matches,audit


def aligned_masks(row,pred,roi,label):
    contour=np.asarray(row['polygons'][label])
    pleft,ptop,pright,pbottom=roi.left,roi.top,roi.left+roi.width,roi.top+roi.height
    left,top=np.floor(np.minimum(contour.min(0),[pleft,ptop])).astype(int)
    right,bottom=np.ceil(np.maximum(contour.max(0)+1,[pright,pbottom])).astype(int)
    reference=np.zeros((bottom-top,right-left),np.uint8)
    prediction=reference.copy()
    cv2.fillPoly(reference,[np.rint((contour-[left,top])*16).astype(np.int32)],1,shift=4)
    if label in ('washer_inner','screw_shaft'):
        outer=np.asarray(row['polygons']['washer_outer' if label=='washer_inner' else 'screw_outer'])
        parent=np.zeros_like(reference)
        cv2.fillPoly(parent,[np.rint((outer-[left,top])*16).astype(np.int32)],1,shift=4)
        reference&=parent
    prediction[ptop-top:pbottom-top,pleft-left:pright-left]=roi.unletterbox(pred)
    return prediction,reference


def visual(frame,truth,pred,label,note):
    side=frame.shape[0]
    panel=Image.new('RGB',(side*4,side+40),'white')
    draw=ImageDraw.Draw(panel)
    outer,child=(0,1) if label.startswith('washer') else (2,3)
    def colored(mask):
        out=np.zeros_like(frame)
        out[mask[outer]>0]=[40,194,210]
        out[mask[child]>0]=[246,176,57]
        return out
    overlay=frame.copy()
    for mask,color in ((truth,(20,236,192)),(pred,(242,162,46))):
        for channel in (outer,child):
            contours,_=cv2.findContours(mask[channel].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contours,-1,color,1)
    for j,(image,title) in enumerate(zip((frame,colored(truth),colored(pred),overlay),
                                        ('ROI','Ground truth','Prediction','GT mint / Pred amber'))):
        panel.paste(Image.fromarray(image),(side*j,18))
        draw.text((side*j+4,2),title,fill='black')
    draw.text((4,side+24),note,fill='black')
    return panel


def evaluate_mode(mode,model,config,device,rows,boxes,out,audit):
    records=[]
    pics=defaultdict(list)
    timings=[]
    rejected=[]
    for row in rows:
        key=row['instance_id']
        if key not in boxes:
            rejected.append(key)
            continue
        frame,truth,active,roi=prepare(row,config,boxes[key])
        x=normalized(frame)[None].to(device)
        def synchronize():
            if device.type=='cuda':
                torch.cuda.synchronize(device)
        if not timings:
            for _ in range(5):
                model(x)
        synchronize()
        start=time.perf_counter()
        pred=masks_from_logits(model(x),config['threshold'])[0]
        synchronize()
        timings.append((time.perf_counter()-start)*1000)
        pred=pred.cpu().numpy().astype(np.uint8)
        valid=np.zeros_like(pred)
        valid[:,roi.content[0],roi.content[1]]=pred[:,roi.content[0],roi.content[1]]
        pred=valid
        for channel in np.flatnonzero(active):
            label=db.LABELS[channel]
            predicted,reference=aligned_masks(row,pred[channel],roi,label)
            result=measure_mask(predicted,reference)
            p,d=projected_dimensions(predicted,label),projected_dimensions(reference,label)
            error={k:abs(p[k]-v) for k,v in d.items() if k in p}
            records.append(dict(instance_id=key,family=row['family'],label=label,box_mode=mode,
                                transform=asdict(roi),geometry_error_px=error,**result))
            pics[label].append((result['dice'],key,frame,truth,pred))
    for label,values in pics.items():
        for which,row in (('best',max(values,key=lambda x:x[0])),('worst',min(values,key=lambda x:x[0]))):
            dice,key,frame,truth,pred=row
            visual(frame,truth,pred,label,f'{label} | {key} | {which} | Dice {dice:.3f}').save(out/f'{mode}_{label}_{which}.png')
    stats={}
    for label in db.LABELS:
        examples=[r for r in records if r['label']==label]
        summary=dict(n=len(examples),empty_prediction=sum(not r['predicted_area_px'] for r in examples))
        for key in ('iou','dice','precision','recall','boundary_f1','boundary_error_px','hd95_px'):
            values=[r[key] for r in examples if r[key] is not None]
            summary[key]=float(np.mean(values)) if values else None
        err=defaultdict(list)
        for row in examples:
            for k,value in row['geometry_error_px'].items():
                err[k].append(value)
        summary['polygon_geometry_mae_px']={k:dict(mae=float(np.mean(v)),n=len(v)) for k,v in err.items()}
        stats[label]=summary
    db.write_json(out/f'{mode}_instances.json',records)
    return dict(total_instances=len(rows),evaluated=len(timings),missing_detector_matches=rejected,
                matching=audit,channels=stats,latency_ms=dict(median=float(np.median(timings)),
                p95=float(np.percentile(timings,95))) if timings else None)


def evaluate(dataset,split,run_dir,out):
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model,state=load_checkpoint(run_dir/'best.pt',device)
    for p,h in state['provenance'].items():
        if db.sha(db.ROOT/p)!=h:
            raise ValueError('Training data/config files changed')
    if db.reference(split/'val.csv') not in state['provenance']:
        raise ValueError('Evaluation must use the checkpoint validation split')
    rows=load_rows(dataset,split,'val')
    model.eval()
    matches,audit=yolo_boxes(rows)
    out.mkdir(exist_ok=False)
    with torch.inference_mode():
        a=evaluate_mode('oracle_box',model,state['config'],device,rows,{r['instance_id']:r['bbox'] for r in rows},out,{})
        b=evaluate_mode('predicted_box',model,state['config'],device,rows,matches,out,audit)
    db.write_json(out/'summary.json',dict(oracle_box=a,predicted_box=b,scope='internal scene-level development',
        boundary_f1_tolerance_original_px=3, timing_scope='U-Net forward plus sigmoid/threshold/containment and GPU synchronization, after input on device',
        geometry_scope='Pixel geometry proxies relative to manual contours; no caliper error'))
    os.environ.setdefault('MPLCONFIGDIR',str((run_dir.parent/'.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    epoch=db.read_csv(run_dir/'epochs.csv')
    for k,label in [('train_loss','Train'),('val_loss','Validation')]:
        plt.plot([int(r['epoch']) for r in epoch],[float(r[k]) for r in epoch],label=label)
    plt.axvline(state['best_epoch'],color='gray',linestyle='--',label='Selected checkpoint')
    plt.xlabel('Epoch')
    plt.ylabel('Masked BCE + Dice')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out/'loss_curve.png',dpi=160)
    plt.close()
    print(f'Oracle Box {a["evaluated"]}/{len(rows)}; frozen YOLO Box {b["evaluated"]}/{len(rows)}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path)
    p.add_argument('--split-version')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    dataset = args.dataset
    if dataset is None:
        record = db.read_json(args.run/'training.json')
        manifests = [Path(p) for p in record['provenance'] if p.endswith('/accepted/instances.json')]
        if len(manifests)!=1:
            p.error('Specify --dataset for this checkpoint')
        dataset = manifests[0].parent.parent
    evaluate(dataset,db.dataset_split(dataset,args.split_version),args.run,args.output or args.run/'evaluation')


if __name__=='__main__':
    main()

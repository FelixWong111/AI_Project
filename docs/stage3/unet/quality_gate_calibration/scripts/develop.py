"""Compare vector and aligned masks on allowed labelled Train data and freeze the gate."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from quality import HERE, ROOT, FIELDS, BOX, metrics, polygon_metrics, quality_gate, rasterize
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha
from scripts.stage3.unet.evaluate_system_ablation import SETTINGS, protect
from src.evaluator import iou
from src.improvements.unet_system_ablation import SystemAblation, Timing
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import load_backend
from src.stage3.unet.metrics import measure_mask

DATA=ROOT/'data/stage3/unet/dataset_v002'
CONFIG=HERE/'configs/protocol.json'
TRAIN=ROOT/'datasets/mechanical_components_v2/public/train/images'
SPECIAL=ROOT/'datasets/mechanical_components_v2/size_special/development'
ARCH=ROOT/'results/baseline3_v2_experiment/size_repair_v2/train_replay_cases.json'
SIZE=ROOT/'outputs/stage3/unet/interval_feasibility/20261206T065511406031Z/development.json'
PREVIOUS=HERE.parent/'geometry_assisted_recovery/results/geo-recovery-20261206/freeze.json'


def table(path,rows):
    import csv
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)


def dev_path(row):
    path=(ROOT/row['original_image_path']).resolve()
    assert path.parent in (TRAIN.resolve(),SPECIAL.resolve())
    assert sha(path)==row['source_sha256']
    return path


def partitions():
    index={x['instance_id']:x for x in read_csv(DATA/'splits/split_v002/train.csv')}
    files={r['instance_id']:r for r in load(DATA/'accepted/instances.json')}
    hold=set(load(CONFIG)['validation_groups'])
    assert len(index)==127 and hold<={r['split_group'] for r in index.values()}
    rows=[]
    for key,s in index.items():
        x=files[key]
        rows.append(x|dict(group=s['split_group'],partition='validation' if s['split_group'] in hold else 'fit'))
    for key in ('scene_group','pixel_sha256','source_sha256'):
        by=defaultdict(set)
        for r in rows:
            by[r[key]].add(r['partition'])
        assert all(len(g)==1 for g in by.values())
    for a in rows:
        for b in rows:
            if a['partition']!=b['partition']:
                assert (int(a['phash'],16)^int(b['phash'],16)).bit_count()>8
    return rows


def matched(items,boxes,minimum):
    if not boxes:
        return {}
    score=np.array([[iou(r['bbox'],[o[k] for k in BOX]) for o in boxes] for r in items])
    rr,cc=linear_sum_assignment(-np.where(score>=minimum,score,0))
    return {items[i]['instance_id']:(boxes[j],float(score[i,j])) for i,j in zip(rr,cc) if score[i,j]>=minimum}


def draw(path,frame,roi,truth,pred):
    base=frame[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width].copy()
    for pair,colors in [(truth,((30,220,70),(30,160,60))),(pred,((240,100,45),(230,185,35)))]:
        for mask,color in zip(pair,colors):
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(base,contours,-1,color,3)
    ratio=min(1.,440/max(base.shape[:2]))
    base=cv2.resize(base,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    ok,data=cv2.imencode('.jpg',base,[cv2.IMWRITE_JPEG_QUALITY,90])
    assert ok
    data.tofile(str(path))


def modifiers(roi,truth,obj,peers):
    outer,child=truth
    cut=outer.copy()
    xs=np.where(outer)[1]
    middle=int(np.median(xs))
    cut[:,max(middle-2,0):middle+3]=0
    clipped=outer.copy()
    clipped[0:2,:]=1
    adjacent=obj|dict(detection_id=-2)
    return [
        ('broken_outer',cut,child,peers),('missing_child',outer,np.zeros_like(child),peers),
        ('roi_truncation',clipped,child,peers),('oversegmentation',np.ones_like(outer),child,peers),
        ('neighbor_adhesion',outer,child,[*peers,adjacent])]


def envelope(rows):
    fit={}
    for cid in (1,2,3,5):
        valid=[r for r in rows if r['partition']=='fit' and r['class_id']==cid and r['detector_class']==cid
               and not r.get('reference_structural') and 'reference' in r]
        groups=sorted({r['group'] for r in valid})
        if len(groups)<3:
            continue
        fit[str(cid)]={}
        for k in FIELDS:
            q1,q3=np.percentile([np.median([r['reference'][k] for r in valid if r['group']==g])
                                  for g in groups],[25,75])
            clean=[r['prediction'][k] for r in valid if r['min_iou']>=load(CONFIG)['fit_prediction_min_channel_iou']
                   and not r['prediction_structural']]
            a,b=np.percentile(clean,[5,95]) if clean else (q1,q3)
            fit[str(cid)][k]=[max(0.,float(min(q1-3*(q3-q1),a))),min(1.,float(max(q3+3*(q3-q1),b)))]
    return fit


def check_features(row,category,fit):
    status=row[category+'_structural']
    if status:
        return status
    limit=fit.get(str(row['mask_class']))
    if not limit:
        return 'INSUFFICIENT_CALIBRATION_DATA'
    failed=[k for k,(lo,hi) in limit.items() if not lo<=row[category][k]<=hi]
    return 'RASTER_ENVELOPE:'+'|'.join(failed) if failed else 'PASS'


def main(out):
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    cfg=load(CONFIG)
    settings=load(SETTINGS)
    checkpoint=ROOT/settings['checkpoint']
    before=protect(checkpoint)
    assert sha(checkpoint)==settings['checkpoint_sha256']
    data=partitions()
    standard={x['image_id']:[{k:o[k] for k in (*BOX,'score','detection_id')}|{'class_id':o['detector_class_id']}
        for o in x['result']['objects']] for x in load(ARCH)}
    standard.update({x['image_id']:x['raw_objects'] for x in load(SIZE) if x['split']=='development'})
    native=load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    study=SystemAblation(native,checkpoint,settings)
    assert (study.config['side'],study.config['padding'],study.config['threshold'])==(192,.18,.5)
    out.mkdir(parents=True,exist_ok=False)
    (out/'overlays').mkdir()
    by_image=defaultdict(list)
    for row in data:
        by_image[row['image_id']].append(row)
    records,challenges=[],[]
    for i,(name,rows) in enumerate(by_image.items(),1):
        peers=standard.get(name,[])
        mapping=matched(rows,peers,cfg['matching_iou'])
        requested=[]
        for row in rows:
            match=mapping.get(row['instance_id'])
            if not match:
                records.append({k:row[k] for k in ('image_id','instance_id','class_id','family','group','partition')}
                               |{'status':'NO_YOLO_ROI'})
                continue
            obj,match_iou=match
            cid=5 if row['family'].endswith('washer') else (row['class_id'] or
                 (obj['class_id'] if obj['class_id'] in (1,2,3) else 1))
            requested.append((row,obj,cid,match_iou))
        if not requested:
            continue
        frame=load_image_bgr(str(dev_path(rows[0])))
        objects=[o|{'class_id':c} for _,o,c,_ in requested]
        masks=study.predict_masks(frame,objects,Timing())
        for (row,obj,cid,match_iou),probed,(roi,outer,child) in zip(requested,objects,masks,strict=True):
            true=rasterize(row,roi)
            box=[obj[k] for k in BOX]
            local=np.array(box)-[roi.left,roi.top,roi.left,roi.top]
            reference=metrics(*true,local,cid)
            prediction=metrics(outer,child,local,cid)
            labels=('washer_outer','washer_inner') if cid==5 else ('screw_outer','screw_shaft')
            pts=[np.asarray(row['polygons'][c],float) for c in labels]
            vector=polygon_metrics(*pts,box)
            overlaps=[measure_mask(a,b) for a,b in zip((outer,child),true,strict=True)]
            structural_r=quality_gate(roi,*true,probed,peers,values=reference)
            structural_p=quality_gate(roi,outer,child,probed,peers,values=prediction)
            saved={k:row[k] for k in ('image_id','instance_id','class_id','family','group','partition')}
            record=saved|dict(status='PAIRED',detector_class=obj['class_id'],mask_class=cid,bbox_iou=match_iou,
                roi=dict(vars(roi)),vector=vector,reference=reference,prediction=prediction,
                reference_structural=structural_r,prediction_structural=structural_p,
                outer_overlap=overlaps[0],child_overlap=overlaps[1],min_iou=min(x['iou'] for x in overlaps))
            records.append(record)
            draw(out/'overlays'/(row['instance_id'].replace('#','_')+'.jpg'),frame,roi,true,(outer,child))
            if row['partition']=='validation' and not structural_r and row['class_id'] in (1,2,3,5):
                for label,a,b,near in modifiers(roi,true,probed,peers):
                    reason=quality_gate(roi,a,b,probed,near)
                    challenges.append(saved|dict(challenge=label,reason=reason or 'MISSED'))
        if i%15==0:
            print(f'Development images {i}/{len(by_image)}',flush=True)
    paired=[r for r in records if r['status']=='PAIRED']
    limits=envelope(paired)
    comparison=[]
    for r in records:
        base={k:v for k,v in r.items() if k not in ('vector','reference','prediction','outer_overlap','child_overlap','roi')}
        if r['status']=='PAIRED':
            base.update(reference_gate=check_features(r,'reference',limits),prediction_gate=check_features(r,'prediction',limits),
                        **{'outer_'+k:v for k,v in r['outer_overlap'].items()},
                        **{'child_'+k:v for k,v in r['child_overlap'].items()})
        comparison.append(base)
    save(out/'paired_features.json',records)
    table(out/'quality_gate_comparison.csv',comparison)
    for stage,name in [('vector','vector_metrics.csv'),('reference','ground_truth_metrics.csv'),('prediction','prediction_metrics.csv')]:
        table(out/name,[{k:r[k] for k in ('image_id','instance_id','family','class_id','partition','group')}|r[stage] for r in paired])
    table(out/'development_validation.csv',[r for r in comparison if r['partition']=='validation'])
    table(out/'validation_challenges.csv',challenges)
    valid=[r for r in comparison if r['partition']=='validation' and r['status']=='PAIRED'
           and r['class_id'] in (1,2,3,5) and r['class_id']==r['detector_class']]
    summary=dict(total=len(records),paired=len(paired),missing=len(records)-len(paired),
                 validation_legal_matched=len(valid),prediction_pass=sum(r['prediction_gate']=='PASS' for r in valid),
                 gt_pass=sum(r['reference_gate']=='PASS' for r in valid),
                 severe_n=sum(r['min_iou']<cfg['severe_prediction_channel_iou'] for r in valid),
                 severe_pass=sum(r['min_iou']<cfg['severe_prediction_channel_iou'] and r['prediction_gate']=='PASS' for r in valid),
                 challenges=len(challenges),unblocked_challenges=sum(r['reason']=='MISSED' for r in challenges),
                 validation_counts=dict(Counter(str(r['class_id']) for r in valid)))
    freeze=dict(limits=limits,validation=summary,protected=before,old_geometry=load(PREVIOUS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in (
                    CONFIG,PREVIOUS,ARCH,SIZE,HERE/'scripts/quality.py',Path(__file__).resolve())})
    assert protect(checkpoint)==before
    save(out/'freeze.json',freeze)
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    main(HERE/'results'/args.run_id)

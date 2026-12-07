"""Evaluate the frozen v002 comparison, including geometry and synchronized ROI timing."""
from collections import defaultdict
from pathlib import Path
import argparse
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.stage3.oracle_contours import measure as measure_contours
from scripts.stage3.unet.evaluate import visual, yolo_boxes
from scripts.stage3.unet.train import load_checkpoint, load_rows
from scripts.stage3.unet.v002_train_suite import NAMES, PROTOCOL, RUNS
from src.stage3.unet import annotations as db
from src.stage3.unet.dataset import Roi, normalized, target_masks
from src.stage3.unet.metrics import measure_mask
from src.stage3.unet.model import masks_from_logits

OUT=RUNS/'v002_comparison'
METRICS=('iou','dice','precision','recall','boundary_f1')
GEOMETRY=('outer_diameter','inner_diameter','underhead_length','thread_major_diameter')


def summary(rows):
    if not rows:return dict(n=0)
    result={k:float(np.mean([r[k] for r in rows])) for k in METRICS}
    tp,fp,fn=(sum(r[k] for r in rows) for k in ('tp','fp','fn'))
    return dict(n=len(rows),empty=sum(r['predicted_area_px']==0 for r in rows),
                **result,micro_iou=tp/max(1,tp+fp+fn),micro_dice=2*tp/max(1,2*tp+fp+fn),
                micro_precision=tp/max(1,tp+fp),micro_recall=tp/max(1,tp+fn))


def raster(points, origin, size):
    mask=np.zeros(size,np.uint8)
    cv2.fillPoly(mask,[np.rint((np.asarray(points)-origin)*16).astype(np.int32)],1,shift=4)
    return mask


def prepare_targets(rows,frames,cfg,boxes):
    prepared={}
    for row in rows:
        key=row['instance_id']
        roi=Roi.from_box(boxes.get(key,row['bbox']),(row['width'],row['height']),cfg['side'],cfg['padding'])
        frame=roi.image(frames[row['image_id']])
        gt,active=target_masks(row,roi)
        outer,child=np.flatnonzero(active)
        parent,sub=db.LABELS[outer],db.LABELS[child]
        q=np.concatenate([np.asarray(v) for v in row['polygons'].values()])
        origin=np.minimum(np.floor(q.min(axis=0)).astype(int),[roi.left,roi.top])
        edge=np.maximum(np.ceil(q.max(axis=0)).astype(int)+1,[roi.left+roi.width,roi.top+roi.height])
        shape=tuple((edge-origin)[::-1])
        truth=(raster(row['polygons'][parent],origin,shape),raster(row['polygons'][sub],origin,shape))
        truth[1][:]&=truth[0]
        lx,ty=np.array([roi.left,roi.top])-origin
        position=np.s_[ty:ty+roi.height,lx:lx+roi.width]
        neighbors=np.zeros(shape,np.uint8)
        for other in rows:
            if other['image_id']!=row['image_id'] or other['instance_id']==key:continue
            label=next(k for k in other['polygons'] if k.endswith('_outer'))
            p=np.asarray(other['polygons'][label])
            if (p.max(axis=0)>=origin).all() and (p.min(axis=0)<edge).all():
                neighbors|=raster(p,origin,shape)
        prepared[key]=(roi,frame,gt,outer,child,truth,position,origin,neighbors)
    return prepared


def largest_outline(mask):
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('EMPTY_MASK')
    c=max(contours,key=cv2.contourArea)
    dominant=cv2.contourArea(c)
    areas=sum(max(0,cv2.contourArea(p)) for p in contours)
    if len(c)<5 or dominant<16:
        raise ValueError('DEGENERATE_COMPONENT')
    if len(contours)>1 and dominant/max(1,areas)<.95:
        raise ValueError('FRAGMENTED_MASK')
    return c[:,0].astype(float),len(contours)


def geometry(outer,child,washer,origin):
    try:
        parent,n1=largest_outline(outer)
        inner,n2=largest_outline(child)
        result,_=measure_contours(parent+origin,inner+origin,[1.,1.],washer,{})
        diagnostic=result['diagnostics']
        return dict(status=result['status'],reason=result['reason'],components=[n1,n2],
                    dimensions={k:float(v['pixels']) for k,v in result['dimensions'].items()},
                    axis=diagnostic.get('axis_xy'),ellipse_rms=[diagnostic.get('outer_ellipse_rms_fraction'),diagnostic.get('inner_ellipse_rms_fraction')],
                    diameter_spread=diagnostic.get('diameter_spread_fraction'),
                    length_endpoints=result['dimensions'].get('underhead_length',{}).get('line_xy'))
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
        return dict(status='UNMEASURABLE',reason=str(exc),dimensions={})


def geometry_stats(rows):
    result={}
    for key in GEOMETRY:
        scope=[r for r in rows if key in r['expected_dimensions']]
        errors=[r['signed_errors'][key] for r in scope if key in r['signed_errors']]
        result[key]=dict(reference_n=len(scope),paired_n=len(errors),
            mae=float(np.mean(np.abs(errors))) if errors else None,
            rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            signed_mean=float(np.mean(errors)) if errors else None,
            max_abs=float(max(map(abs,errors))) if errors else None)
    return dict(total=len(rows),reliable=sum(r['prediction_geometry']['status']=='MEASURED_CANDIDATE' for r in rows),
                gt_reliable=sum(r['reference_status']=='MEASURED_CANDIDATE' for r in rows),by_dimension=result)


def save_view(frame,gt,pred,outer,child,note,path):
    panel=visual(frame,gt,pred,db.LABELS[outer],note)
    s=frame.shape[0]
    out=Image.new('RGB',(6*s,s+40),'white')
    out.paste(panel,(0,0))
    draw=ImageDraw.Draw(out)
    for index,c in enumerate((outer,child),4):
        a,b=gt[c].astype(bool),pred[c].astype(bool)
        view=np.zeros_like(frame)
        view[a&b]=[65,65,65]
        view[b&~a]=[255,105,67]
        view[a&~b]=[65,160,255]
        out.paste(Image.fromarray(view),(index*s,18))
        draw.text((index*s+4,2),f'{db.LABELS[c]} FP/FN',fill='black')
    out.save(path,optimize=False)


def eval_model(model,cfg,rows,prepared,matched,mode,path,views):
    records=[]
    geometries=[]
    if views:(path/'views'/mode).mkdir(parents=True,exist_ok=True)
    for row in rows:
        key=row['instance_id']
        roi,frame,gt,outer,child,truth,position,origin,neighbors=prepared[key]
        covered=mode=='oracle_box' or key in matched
        predicted=np.zeros_like(gt)
        if covered:
            raw=masks_from_logits(model(normalized(frame)[None].cuda()),cfg['threshold'])[0].cpu().numpy()
            predicted[:,roi.content[0],roi.content[1]]=raw[:,roi.content[0],roi.content[1]]
        pg=[]
        for idx,t in zip((outer,child),truth):
            p=np.zeros_like(t)
            p[position]=roi.unletterbox(predicted[idx])
            m=measure_mask(p,t)
            a,b=p.astype(bool),t.astype(bool)
            m.update(tp=int((a&b).sum()),fp=int((a&~b).sum()),fn=int((~a&b).sum()))
            if idx==child and outer==2:
                head=truth[0].astype(bool)&~b
                m.update(shaft_fp_on_head=int((a&head).sum()),
                         shaft_fp_on_annotated_neighbors=int((a&~b&neighbors.astype(bool)).sum()),
                         shaft_components_over_1pct=component_count(p))
            records.append(dict(instance_id=key,scene=row['scene_group'],family=row['family'],
                label=db.LABELS[idx],matched=covered,**m))
            pg.append(p)
        gold=geometry(*truth,outer==0,origin)
        estimate=geometry(*pg,outer==0,origin) if covered else dict(status='DETECTOR_UNMATCHED',dimensions={})
        dims=gold['dimensions']
        delta={k:estimate['dimensions'][k]-v for k,v in dims.items() if k in estimate['dimensions']}
        axis_error=None; shoulder_error=None
        if estimate.get('axis') and gold.get('axis'):
            cosine=abs(float(np.dot(estimate['axis'],gold['axis'])))
            axis_error=float(np.degrees(np.arccos(np.clip(cosine,0,1))))
            shoulder_error=float(np.linalg.norm(np.subtract(estimate['length_endpoints'][0],gold['length_endpoints'][0])))
        metal_iou=None
        if outer==0:
            pm=pg[0]&(1-pg[1])
            gm=truth[0]&(1-truth[1])
            metal_iou=float((pm&gm).sum()/max(1,(pm|gm).sum()))
        geometries.append(dict(instance_id=key,family=row['family'],reference_status=gold['status'],expected_dimensions=dims,
            prediction_geometry=estimate,signed_errors=delta,shaft_axis_error_degrees=axis_error,
            shoulder_error_px=shoulder_error,washer_metal_iou=metal_iou))
        if views:
            save_view(frame,gt,predicted,outer,child,f'{key} | {mode} | {"MATCHED" if covered else "DETECTOR UNMATCHED"}',
                      path/'views'/mode/(key.replace('#','_g')+'.png'))
    db.write_json(path/f'{mode}_instances.json',records)
    db.write_json(path/f'{mode}_geometry.json',geometries)
    result=dict(total=len(rows),covered=sum(r['matched'] for r in records)//2,
                unmatched=sorted({r['instance_id'] for r in records if not r['matched']}),
                geometry=geometry_stats(geometries))
    for scope,rr in (('all',records),('matched',[r for r in records if r['matched']])):
        axes={'channel':db.LABELS,'scene':sorted({r['scene'] for r in rr})}
        result[scope]={k:{name:summary([r for r in rr if r[key]==name]) for name in names}
            for k,(key,names) in zip(('channels','scenes'),(('label',axes['channel']),('scene',axes['scene'])))}
        result[scope]['overall']=summary(rr)
        result[scope]['macro_channels']={metric:float(np.mean([r[metric] for r in result[scope]['channels'].values() if r['n']]))
                                         for metric in METRICS}
        result[scope]['shaft_by_family']={f:summary([r for r in rr if r['family']==f and r['label']=='screw_shaft'])
            for f in sorted({r['family'] for r in rr if r['label']=='screw_shaft'})}
    return result


def component_count(mask):
    n,_,stats,_=cv2.connectedComponentsWithStats(mask)
    return int(sum(stats[1:n,cv2.CC_STAT_AREA]>=max(2,int(mask.sum()*.01))))


def convolution_macs(model,side):
    operations=[]
    def count(layer,_inputs,out):
        y,x=layer.kernel_size
        operations.append(out.numel()*layer.in_channels//layer.groups*y*x)
    hooks=[layer.register_forward_hook(count) for layer in model.modules() if isinstance(layer,torch.nn.Conv2d)]
    try:
        model(torch.zeros((1,3,side,side),device='cuda'))
    finally:
        for hook in hooks: hook.remove()
    return sum(operations)


def benchmark(model,rows,frames,cfg):
    def stats(samples):
        return dict(mean=float(np.mean(samples)),median=float(np.median(samples)),p95=float(np.percentile(samples,95)),
                    max=float(np.max(samples)))
    bench=[]
    for size in (1,3,5,10):
        for strategy in ('serial','batch'):
            torch.cuda.reset_peak_memory_stats()
            phases=defaultdict(list)
            for rep in range(-6,24):
                picks=[rows[(max(0,rep)*size+j)%len(rows)] for j in range(size)]
                batches=[picks] if strategy=='batch' else [[r] for r in picks]
                sums=np.zeros(3)
                for batch in batches:
                    torch.cuda.synchronize()
                    t0=time.perf_counter()
                    rr=[Roi.from_box(r['bbox'],(r['width'],r['height']),cfg['side'],cfg['padding']) for r in batch]
                    inp=torch.stack([normalized(q.image(frames[r['image_id']])) for r,q in zip(batch,rr)]).cuda()
                    torch.cuda.synchronize()
                    t1=time.perf_counter()
                    pred=model(inp)
                    torch.cuda.synchronize()
                    t2=time.perf_counter()
                    out=masks_from_logits(pred,cfg['threshold']).cpu().numpy()
                    for q,m in zip(rr,out):
                        for channel in m:q.unletterbox(channel)
                    torch.cuda.synchronize()
                    t3=time.perf_counter()
                    sums+=np.subtract((t1,t2,t3),(t0,t1,t2))*1000
                    del inp,pred
                if rep>=0:
                    for key,v in zip(('preprocess','forward','postprocess','total'),(*sums,sums.sum())):phases[key].append(v)
            bench.append(dict(n_rois=size,strategy=strategy,repeats=24,warmup=6,
                              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              latency_ms={k:stats(v) for k,v in phases.items()}))
    return bench


def validate_provenance(checkpoint):
    for p,h in checkpoint['provenance'].items():
        assert db.sha(db.ROOT/p)==h,p


def frozen_geometry(rows,matching,details,prepared):
    records=[]
    for r in rows:
        k=r['instance_id']
        _,_,_,o,_,truth,_,origin,_=prepared[k]
        gold=geometry(*truth,o==0,origin)
        match=matching.get(k)
        m=details[r['image_id']].get('frozen_dimensions',{}).get(str(match['detection_id']),{}) if match else {}
        g=m.get('measurement',{})
        dx={k:float(v['pixels']) for k,v in g.get('dimensions',{}).items()}
        records.append(dict(instance_id=k,family=r['family'],reference_status=gold['status'],expected_dimensions=gold['dimensions'],
            prediction_geometry=dict(status=g.get('status',m.get('conclusion','DETECTOR_UNMATCHED')),
                                      reason=m.get('reason',g.get('reason','')),dimensions=dx),
            signed_errors={k:dx[k]-v for k,v in gold['dimensions'].items() if k in dx}))
    return dict(summary=geometry_stats(records),instances=records)


def controls(dataset,split,rows):
    from scripts.stage3.unet.create_splits import joined_groups
    past=db.ROOT/'data/stage3/unet/dataset_v001'
    old=load_rows(past,db.dataset_split(past),'train')
    now=load_rows(dataset,split,'train')
    val_ids={r['instance_id'] for r in rows}
    groups,near=joined_groups([*old,*now,*rows])
    overlaps=[]
    for group in groups.values():
        if {r['instance_id'] for r in group}&val_ids:
            if any(r['instance_id'] not in val_ids for r in group):
                overlaps.extend(r['instance_id'] for r in group if r['instance_id'] in val_ids)
    if overlaps:
        raise ValueError(f'Pilot comparison requires exclusion of shared held-out groups: {overlaps}')
    db.write_json(OUT/'pilot_common_set.json',dict(shared_evaluation_instances=sorted(val_ids),
        v001_train=len(old),v002_train=len(now),no_overlap_by_scene_known_specimen_pixel_and_phash=True,
        unknown_specimen_id_precludes_proving_specimen_independence=True))


def run_suite(only=None):
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    dataset=db.ROOT/db.CURRENT_DATASET
    split=db.dataset_split(dataset)
    rows=load_rows(dataset,split,'val')
    cfg=db.read_json(PROTOCOL)
    assert len(rows)==20
    controls(dataset,split,rows)
    frames={}
    for r in rows:
        if r['image_id'] not in frames:
            with Image.open(db.ROOT/r['original_image_path']) as source:
                frames[r['image_id']]=source.convert('RGB')
    detection_path=OUT/'frozen_yolo.json'
    if detection_path.exists():
        data=db.read_json(detection_path)
        boxes,matching,details=(data[k] for k in ('boxes','matching','scenes'))
    else:
        details={}
        boxes,matching=yolo_boxes(rows,detector_audit=details,frozen_geometry=True)
        db.write_json(detection_path,dict(boxes=boxes,matching=matching,scenes=details))
    gt=prepare_targets(rows,frames,cfg,{})
    yolo=prepare_targets(rows,frames,cfg,boxes)
    db.write_json(OUT/'frozen_geometry.json',frozen_geometry(rows,matching,details,yolo))
    jobs=[('pilot',1205,RUNS/'pilot_v001')]
    jobs.extend((key,seed,RUNS/path/f'seed_{seed}') for key,path in NAMES.items() for seed in cfg['seeds'])
    jobs.extend((f'ablation_{i}',seed,RUNS/'v002_data_ablation'/f'subset_{i}'/f'seed_{seed}') for i in (1,2) for seed in cfg['seeds'])
    for key,seed,p in jobs:
        if only and key!=only:continue
        if not (p/'training.json').is_file():raise FileNotFoundError(p/'training.json')
        out=OUT/'evaluations'/f'{key}_{seed}'
        if (out/'summary.json').exists():continue
        out.mkdir(parents=True,exist_ok=True)
        model,checkpoint=load_checkpoint(p/'best.pt','cuda:0')
        validate_provenance(checkpoint)
        config=checkpoint['config']
        del checkpoint
        assert (config['side'],config['padding'],config['threshold'])==(cfg['side'],cfg['padding'],cfg['threshold'])
        model.eval()
        with torch.inference_mode():
            oracle=eval_model(model,config,rows,gt,boxes,'oracle_box',out,key in NAMES or key=='pilot')
            predicted=eval_model(model,config,rows,yolo,boxes,'predicted_box',out,key in NAMES or key=='pilot')
            speed=benchmark(model,rows,frames,config) if key in NAMES else []
            macs=convolution_macs(model,config['side'])
        db.write_json(out/'summary.json',dict(key=key,seed=seed,oracle_box=oracle,predicted_box=predicted,
            benchmark=speed,checkpoint=db.reference(p/'best.pt'),checkpoint_sha256=db.sha(p/'best.pt'),
            checkpoint_bytes=(p/'best.pt').stat().st_size,conv_macs=macs,training=db.read_json(p/'training.json')))
        print('Evaluated',key,seed,'YOLO',predicted['covered'],'/20',flush=True)
        del model


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',choices=['pilot',*NAMES,'ablation_1','ablation_2'])
    run_suite(parser.parse_args().only)

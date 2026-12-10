"""Frozen ownership ablation using development scenes and one Val80 replay."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
UNET=HERE.parents[1]/'unet'
sys.path[:0]=[str(ROOT),str(UNET/'residual_explanation/scripts')]

import cv2
import numpy as np
import torch

from ownership import METHODS, BOX, assign, changed_boundary_evidence, surrounding
from development_gate import H3, hardware, load, protect, read_csv, save, sha, table
from develop import ARCH, SIZE, DATA as V002, partitions, matched, dev_path
from run_replay import Masks, Native, QC, variant, print_image, bind
from inner_hole import shape_features, check_features
from quality import quality_gate, metrics, local_box
from recovery import execute, geometry_evidence, supports_band, targets
from scripts.stage3.unet.evaluate_system_ablation import ORDERS, VAL, SETTINGS, validate_pair
from src.evaluator import iou
from src.models.baseline1.features import load_image_bgr
from src.stage3.unet.metrics import projected_dimensions
from src.models.baseline3.inference import _observations
from src.work_orders import load_cases, reference_counts

PUBLIC=ROOT/'datasets/mechanical_components_v2/public/train'
PRIOR=UNET/'residual_explanation/results/residual-20261206'
SUPPORTED=(1,2,3,5)
FROZEN_H3=load(H3/'freeze.json')
FROZEN_QC=load(QC)
WASHER_LABELS=('washer_outer','washer_inner')
SCREW_LABELS=('screw_outer','screw_shaft')
INIT_TIMES=dict(outer192_ms=0.,hole256_ms=0.,mask_postprocess_ms=0.,roi_ms=0.)


def frame_probabilities(study,frame,objects):
    """Capture fine-grained probabilities through the existing H3 ROI runner."""
    detections={}
    probability={}
    for family in ((1,2,3),(5,)):
        items=[o for o in objects if o['class_id'] in family]
        captured={}
        from inner_hole import binary

        def extract(roi,p):
            captured[roi]=p[0].copy()
            return binary(roi,p)

        cache=object.__new__(Masks)
        bind(Masks.__init__,binary=extract)(cache,study,frame,items)
        cache.high=True
        for o in items:
            k=o['detection_id']
            if (k,192) not in cache.rows:
                continue
            roi,outer,child=cache.predict_masks(frame,[o],None)[0]
            detections[k]=(roi,outer,child)
            probability[k]=cv2.resize(captured[roi][roi.content],(roi.width,roi.height),
                                      interpolation=cv2.INTER_NEAREST)
            assert np.array_equal(probability[k]>=.5,outer!=0)
    return detections,probability


class SuppliedMasks:
    def __init__(self,study,parts):
        self.study=study
        self.parts=parts

    def __getattr__(self,key):
        return getattr(self.study,key)

    def predict_masks(self,frame,objects,timing):
        try:
            return [self.parts[o['detection_id']] for o in objects]
        except KeyError:
            raise RuntimeError('Frozen ROI mask unavailable') from None

    def elapsed(self,high):
        return INIT_TIMES


def variants(frame, raw, parts, probability):
    objects={r['detection_id']:r for r in raw['objects']}
    win=surrounding(parts,frame)
    all_parts,ambiguous=assign(frame,win,objects,parts,probability)
    guards={m:{} for m in METHODS}
    if not parts:
        return all_parts,ambiguous,guards,win
    for mode in METHODS[1:]:
        for k,b in parts.items():
            r=b[0]
            guards[mode][k]=changed_boundary_evidence(frame,b,all_parts[mode][k],ambiguous[mode][win.roi(r)])
    return all_parts,ambiguous,guards,win


def h3_geometry(study,frame,box,peers,parts,guard):
    """Probe existing quality and size gates in isolation on each supplied mask."""
    if guard:
        return guard,None,False
    r,o,h=parts
    cid=box['class_id']
    limits=FROZEN_QC['limits'].get(str(cid))
    if limits is None:
        return 'INSUFFICIENT_CALIBRATION_DATA',None,False
    if cid==5:
        reason,features=shape_features(frame,r,o,h,box,peers,limits)
        reason=reason or check_features(features,limits['child_fraction'],FROZEN_H3['inner_gate'])
    else:
        values=metrics(o,h,local_box(box,r),cid)
        reason=quality_gate(r,o,h,box,peers,limits,values)
    if reason:
        return 'GATE:'+reason,None,False
    old=FROZEN_QC['old_geometry']
    f=old|dict(shape={k:{} for k in old['shape']})
    try:
        evidence=geometry_evidence(study.native,frame,parts,box,peers,study.settings,study.config,f)
    except (ValueError,cv2.error,np.linalg.LinAlgError):
        return 'GEOMETRY_EXCEPTION',None,True
    return supports_band(study.native,evidence,cid),evidence.business,True


def system(study,frame,raw,orders,all_parts,guards,original=None):
    native=Native(study.native,frame,raw)
    a,cap,legacy,_=original or execute(native,frame,raw,orders)
    result={}
    for mode in METHODS:
        safe={k:p if not guards[mode].get(k) else all_parts['O0'][k] for k,p in all_parts[mode].items()}
        (v,c,events,_,_),_=variant(SuppliedMasks(study, safe),study,frame,raw,orders,a,legacy,
                               cap,FROZEN_QC,FROZEN_H3,True,True)
        validate_pair(raw,a,v,orders)
        assert v['counts']==a['counts']
        assert a['status']=='REVIEW' or v==a
        assert v['non_catalogue_count']==a['non_catalogue_count']
        result[mode]=(v,c,events)
    return result


def probe_poly(win,row):
    labels=WASHER_LABELS if row['family'].endswith('washer') else SCREW_LABELS
    result=[]
    for label in labels:
        mask=np.zeros((win.h,win.w),np.uint8)
        points=np.asarray(row['polygons'][label])-np.array([win.x,win.y])
        cv2.fillPoly(mask,[np.rint(points*16).astype(np.int32)],1,shift=4)
        result.append(mask.astype(bool))
    assert result[0].any() and result[1].any(),row['instance_id']
    return result


def lift(win,r,mask):
    full=np.zeros((win.h,win.w),bool)
    full[win.roi(r)]=mask
    return full


def local_metrics(pred,ref):
    """Exact requested 3px F1 using Euclidean dilation of each boundary."""
    tp=int(np.count_nonzero(pred&ref))
    n,m=int(pred.sum()),int(ref.sum())
    result=dict(iou=tp/max(1,n+m-tp),dice=2*tp/max(1,n+m),precision=tp/max(1,n),recall=tp/max(1,m),
                boundary_f1=0.,predicted_area_px=n,truth_area_px=m)
    if n and m:
        x,y,w,h=cv2.boundingRect((pred|ref).astype(np.uint8))
        tile=np.s_[max(0,y-4):y+h+4,max(0,x-4):x+w+4]
        cross=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
        yy,xx=np.ogrid[-3:4,-3:4]
        disk=(xx*xx+yy*yy<=9).astype(np.uint8)
        p,t=(z[tile].astype(np.uint8) for z in (pred,ref))
        a,b=(z^cv2.erode(z,cross,borderType=cv2.BORDER_CONSTANT,borderValue=0) for z in (p,t))
        precision=float((a&cv2.dilate(b,disk)).sum()/a.sum())
        recall=float((b&cv2.dilate(a,disk)).sum()/b.sum())
        result['boundary_f1']=2*precision*recall/max(1e-12,precision+recall)
    return result


def mask_group(frame,part,annot):
    win=surrounding(part,frame,annot)
    polys={a['instance_id']:probe_poly(win,a) for a in annot}
    return win,polys


def measure_development(study,frame,raw,annot,win,polys,all_parts,inside,amb,guards,base_key,public_gt):
    matches=matched(annot,raw['objects'],.5)
    aligned={x[0]['detection_id']:key for key,x in matches.items()}
    # Physical adjacency is a diagnostic proxy from rectangles, independent
    # of the predictions. Contamination itself always uses human polygons.
    rows, geo=[],[]
    for ann in annot:
        aid=ann['instance_id']
        box=matches.get(aid,(None,None))[0]
        family='washer' if ann['family'].endswith('washer') else 'screw'
        record=base_key|dict(instance_id=aid, class_id=ann['class_id'],label_family=ann['family'],mask_ground_truth='POLYGON',
                            detected_class=None if box is None else box['class_id'],
                            detection_id=None if box is None else box['detection_id'],match_iou=matches.get(aid,(None,None))[1])
        route=(5,) if family=='washer' else (1,2,3)
        if box is None or box['class_id'] not in route or box['detection_id'] not in all_parts['O0']:
            reason='NO_DETECTION' if box is None else 'UNSUPPORTED_OR_WRONG_ROI_ROUTE'
            for mode in METHODS:
                rows.append(record|dict(method=mode,scoring_status=reason))
            continue
        key=box['detection_id']
        a,b=polys[aid]
        truth=a&~b if family=='washer' else a
        reference_poly=ann['bbox']
        local_objects=[o for o in raw['objects'] if o['detection_id']!=key]
        outer_base=all_parts['O0'][key]
        alleged_neighbors=[]
        for peer in local_objects:
            peer_id=peer['detection_id']
            p=np.array([peer[k] for k in BOX]); q=np.array(reference_poly)
            gap=np.linalg.norm(np.maximum(0,np.maximum(p[:2]-q[2:],q[:2]-p[2:])))
            if gap<=.15*max(1.,np.linalg.norm(q[2:]-q[:2])):
                alleged_neighbors.append(peer)
        known={aligned[p['detection_id']] for p in alleged_neighbors if p['detection_id'] in aligned}
        unlabelled=sum(p['detection_id'] not in aligned for p in alleged_neighbors)
        for o in public_gt:
            true_box=[float(o[k]) for k in BOX]
            if iou(true_box,reference_poly)>=.5 or any(iou(true_box,[p[k] for k in BOX])>=.5 for p in local_objects):
                continue
            q=np.array(reference_poly)
            z=np.array(true_box)
            if np.linalg.norm(np.maximum(0,np.maximum(z[:2]-q[2:],q[:2]-z[2:])))<=.15*np.linalg.norm(q[2:]-q[:2]):
                unlabelled+=1
        peer_truth=np.zeros_like(truth)
        for p in known:
            po,pc=polys[p]
            other=next(r for r in annot if r['instance_id']==p)
            peer_truth|=po&~pc if other['family'].endswith('washer') else po
        peer_truth&=~truth
        existing=[]
        for mode in METHODS:
            r,o,c=all_parts[mode][key]
            guard=guards[mode].get(key,'')
            repeat=next((cached for oo,cc,g,cached in existing if g==guard and
                         np.array_equal(o,oo) and np.array_equal(c,cc)),None)
            if repeat is None:
                outer,child=lift(win,r,o),lift(win,r,c)
                segmented=outer&~child if family=='washer' else outer
                m=local_metrics(segmented,truth)
                oi,ci=local_metrics(outer,a)['iou'],local_metrics(child,b)['iou']
                reason,measurement,quality=h3_geometry(study,frame,box,raw['objects'],(r,o,c),guard)
                projected=[]
                for mask,g,label in [(outer,a,'washer_outer'),(child,b,'washer_inner')] if family=='washer' else [(child,b,'screw_shaft')]:
                    projected.append((label,projected_dimensions(mask,label),projected_dimensions(g,label)))
                repeat=(segmented,m,oi,ci,reason,measurement,quality,projected)
                existing.append((o,c,guard,repeat))
            segmented,m,oi,ci,reason,measurement,quality,projected=repeat
            no=np.count_nonzero(segmented)
            contamination=(float((segmented&peer_truth).sum()/no) if no else None) if known else None
            contested=lift(win,r,amb[mode][inside.roi(r)] & (outer_base[1]!=0))
            shared=0
            for p in alleged_neighbors:
                k=p['detection_id']
                if k not in all_parts[mode]:
                    continue
                pr,po,pc=all_parts[mode][k]
                metal=po&~pc if p['class_id']==5 else po
                shared+=int((segmented&lift(win,pr,metal)).sum())
            is_known=bool(known and not unlabelled)
            rec=record|dict(method=mode,scoring_status='SCORED',has_near_neighbor=bool(alleged_neighbors or unlabelled),
                nearby_box_overlap=any(iou([o[k] for k in BOX],reference_poly)>0 for o in alleged_neighbors),
                annotated_neighbors=len(known),unknown_neighbors=unlabelled,
                neighbor_truth_status='PARTIAL_OR_NO_MASK_GROUND_TRUTH' if unlabelled else 'POLYGON' if known else 'NO_NEAR_NEIGHBOR',
                coverage=m['recall'],neighbor_contamination=contamination,ambiguity_ratio=int(contested.sum())/max(1,int(outer_base[1].sum())),
                instance_separation_success=bool(m['recall']>=.9 and contamination is not None and contamination<=.01 and shared==0)
                    if is_known else None, shared_prediction_px=shared,
                outer_iou=oi,child_iou=ci,ownership_gate=guard,**m)
            rows.append(rec)
            geo_key=record|dict(method=mode,quality_pass=quality,geometry_success=measurement is not None,
                               frozen_band_acceptance=not reason,reason=reason,physical_caliper='NOT_AVAILABLE')
            for lab,proj,expected in projected:
                for dim,value in expected.items():
                    geo.append(geo_key|dict(projection_key=lab+'_'+dim,polygon_px=value,predicted_px=proj.get(dim),
                        absolute_projection_error_px=abs(proj[dim]-value) if dim in proj else None))
    return rows,geo


def contours(canvas,mask,color,thickness):
    cc,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas,cc,-1,color,thickness)


def visual(path,frame,win,inside,polys,parts,amb):
    tiles=[]
    original=win.image(frame)
    for mode in ('GT',*METHODS):
        canvas=original.copy()
        if mode=='GT':
            for a,b in polys.values():
                contours(canvas,a,(80,250,80),3)
                contours(canvas,b,(240,200,80),3)
        else:
            for i,(r,o,c) in enumerate(parts[mode].values()):
                color=((255,180,30),(60,230,130),(70,80,245),(160,110,255),(50,210,240))[i%5]
                contours(canvas,lift(win,r,o),color,3)
                contours(canvas,lift(win,r,c),color,2)
            r=amb[mode]
            am=np.zeros(canvas.shape[:2],bool)
            am[inside.y-win.y:inside.y-win.y+inside.h,inside.x-win.x:inside.x-win.x+inside.w]=r
            canvas[am]=(canvas[am].astype(float)*.32+np.array([220,60,230])*.68).astype(np.uint8)
        view=cv2.resize(canvas,(425,310),interpolation=cv2.INTER_AREA)
        view=cv2.copyMakeBorder(view,26,0,0,0,cv2.BORDER_CONSTANT,value=(22,22,22))
        cv2.putText(view,mode,(10,19),cv2.FONT_HERSHEY_SIMPLEX,.62,(250,250,250),1,cv2.LINE_AA)
        tiles.append(view)
    print_image(path,np.vstack((np.hstack(tiles[:3]),np.hstack(tiles[3:]))))


def journal(filename,records):
    table(HERE/filename,records)


def group_records():
    train=partitions()
    split=read_csv(V002/'splits/split_v002/val.csv')
    index={r['instance_id']:r for r in load(V002/'accepted/instances.json')}
    vals=[index[r['instance_id']]|dict(partition='segmentation_holdout',group=r['split_group']) for r in split]
    rows=train+vals
    groups=defaultdict(list)
    graph=defaultdict(set)
    for row in rows:
        groups[row['image_id']].append(row)
        for field in ('source_sha256','pixel_sha256','scene_group','group'):
            graph[field,row[field]].add(row['partition'])
    assert all(len(x)==1 for x in graph.values())
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if a['partition']!=b['partition']:
                assert (int(a['phash'],16)^int(b['phash'],16)).bit_count()>8,(a['image_id'],b['image_id'])
    return groups


def predictions():
    yolo={}
    for r in load(ARCH):
        yolo[r['image_id']]=[{k:o[k] for k in (*BOX,'score')}|{'class_id':o['detector_class_id']} for o in r['result']['objects']]
    for r in load(SIZE):
        if r['split']=='development':
            yolo[r['image_id']]=r['raw_objects']
    return yolo


def detection_observations(frame,boxes):
    return _observations([[o[k] for k in (*BOX,'score','class_id')] for o in boxes],*frame.shape[1::-1])


def system_row(name,src,mode,v,cap,events,truth,condition,original):
    takes=[e for e in events if e.get('selection') in ('C5_ORIGINAL_BANDS','SCREW_MASK_SEEDED_V2_EXTERIOR') and not e.get('integration')]
    return dict(image_id=name,source=src,method=mode,condition=condition,truth=truth,status=v['status'],
         original=original['status'],target_attempts=len(events),geometry_takeovers=len(takes),
         takeover_detection_ids=str([e['detection_id'] for e in takes]),geometry_events=str([(e['detection_id'],
             e.get('selection'),e.get('business_gate')) for e in events]),id0=v['non_catalogue_count'],
         id0_truth='',count_vector=str(v['counts']),residual=int(cap.residual.sum()) if cap.residual is not None else None,
         foreground_pass=v['inspection']['foreground']['counts_complete'],
         reason=' | '.join(v['inspection']['decision_failure_reasons']+v['inspection']['decision_review_reasons']))


def summarize_system(rows):
    result=[]
    for src in sorted({r['source'] for r in rows}):
        ref={r['image_id']:r for r in rows if r['source']==src and r['method']=='O0'}
        for mode in METHODS:
            sel=[r for r in rows if r['source']==src and r['method']==mode]
            c=Counter((r['truth'],r['status']) for r in sel)
            result.append(dict(source=src,method=mode,images=len(sel),
                accuracy=(c['PASS','PASS']+c['FAIL','FAIL'])/len(sel),correct_pass=c['PASS','PASS'],correct_fail=c['FAIL','FAIL'],
                false_pass=c['FAIL','PASS'],false_fail=c['PASS','FAIL'],review=sum(r['status']=='REVIEW' for r in sel),
                id0_truth_scenes=sum(int(r['id0_truth'])>0 for r in sel),
                id0_scenes_failed=sum(int(r['id0_truth'])>0 and r['status']=='FAIL' for r in sel),
                id0_wrong_pass=sum(int(r['id0_truth'])>0 and r['status']=='PASS' for r in sel),
                fronts_clear=sum(r['foreground_pass'] for r in sel),geometry_takeovers=sum(r['geometry_takeovers'] for r in sel),
                target_attempts=sum(r['target_attempts'] for r in sel),correct_pass_recovered=sum(
                    r['truth']=='PASS' and r['status']=='PASS' and ref[r['image_id']]['status']=='REVIEW' for r in sel),
                baseline_pass_regression=sum(ref[r['image_id']]['status']=='PASS' and r['status']!='PASS' for r in sel)))
    return result


def summarize_mask(rows):
    summary=[]
    for part in sorted({r['partition'] for r in rows}):
        for family in ('all','washer','screw'):
            for focus in ('all','near','isolated','id0'):
                for mode in METHODS:
                    s=[r for r in rows if r['partition']==part and r['method']==mode and r['scoring_status']=='SCORED'
                       and (family=='all' or r['label_family'].endswith(family)) and
                       (focus=='all' or focus=='near' and r['has_near_neighbor'] or focus=='isolated' and not r['has_near_neighbor']
                        or focus=='id0' and r['class_id']==0)]
                    if not s:
                        continue
                    item=dict(partition=part,family=family,stratum=focus,method=mode,n=len(s),scenes=len({r['image_id'] for r in s}))
                    for k in ('iou','dice','boundary_f1','precision','recall','coverage','neighbor_contamination',
                              'ambiguity_ratio','instance_separation_success','outer_iou','child_iou'):
                        known=[r[k] for r in s if r[k] is not None]
                        item[k]=float(np.mean(known)) if known else 'NOT_AVAILABLE'
                        if k in ('neighbor_contamination','instance_separation_success'):
                            item[k+'_n']=len(known)
                    summary.append(item)
    return summary


def freeze_sources(checkpoint):
    base=protect(checkpoint)
    pths=[Path(__file__),HERE/'ownership.py',HERE/'experiment_protocol.md',QC,H3/'freeze.json',SETTINGS,
          ARCH,SIZE,V002/'accepted/instances.json',V002/'splits/split_v002/val.csv',
          PUBLIC/'ground_truth_images.csv',PUBLIC/'ground_truth_objects.csv',PRIOR/'val80/trace.json',
          UNET/'quality_gate_calibration/configs/protocol.json',ROOT/'src/stage3/unet/metrics.py']
    for sub in ('geometry_assisted_recovery','quality_gate_calibration','inner_hole_optimization','residual_explanation'):
        pths.extend(sorted((UNET/sub/'scripts').glob('*.py')))
    return base|{p.resolve().relative_to(ROOT).as_posix():sha(p) for p in pths}


def verify(hashes):
    assert all(sha(ROOT/p)==h for p,h in hashes.items())


def additional_development(groups):
    # Ordered sample within each documented image condition; no prediction filter.
    rows=read_csv(PUBLIC/'ground_truth_images.csv')
    ordered=defaultdict(list)
    for r in rows:
        if r['image_id'] not in groups:
            ordered[r['condition'],r['ground_truth_label']].append(r)
    # Eight per condition, alternating truth strata, sorted by source ID.
    for _,sub in sorted(ordered.items()):
        for j in np.linspace(0,len(sub)-1,min(4,len(sub)),dtype=int):
            yield sub[j]


def devel():
    assert not (HERE/'freeze.json').exists()
    study,checkpoint=hardware()
    hashes=freeze_sources(checkpoint)
    data=group_records(); yolo=predictions()
    gt={r['image_id']:r for r in read_csv(PUBLIC/'ground_truth_images.csv')}
    boxes=defaultdict(list)
    for r in read_csv(PUBLIC/'ground_truth_objects.csv'):
        if r['ignore']=='0':
            boxes[r['image_id']].append(r)
    priors={r['image_id']:r['derived_sha256'] for r in read_csv(PUBLIC.parents[1]/'manifests/provenance.csv') if r['kind']=='train'}
    samples=[]
    for name,items in sorted(data.items()):
        path=dev_path(items[0])
        samples.append((name,path,items[0]['partition'],items[0]['group'],items))
    for r in additional_development(data):
        name=r['image_id']; path=ROOT/r['image_path']
        assert path.parent==(PUBLIC/'images')
        assert sha(path)==priors[name]
        samples.append((name,path,'box_only_development',r['scene_group_id'],[]))
    graph=defaultdict(set)
    for name,path,part,group,ann in samples:
        graph['split_group',group].add(part)
        if name in gt:
            graph['scene_group',gt[name]['scene_group_id']].add(part)
    assert all(len(v)==1 for v in graph.values())
    output,geo,sysrows,inventory=[],[],[],[]
    (HERE/'overlays').mkdir(exist_ok=True)
    drawings=Counter()
    checkpoint_log=HERE/'development_journal.jsonl'
    completed={}
    if checkpoint_log.exists():
        for line in checkpoint_log.read_text(encoding='utf-8').splitlines():
            rec=json.loads(line)
            assert rec['script_sha']==sha(Path(__file__)) and rec['method_sha']==sha(HERE/'ownership.py')
            key=rec['inventory']['image_id']
            assert key not in completed
            completed[key]=rec
            output.extend(rec['output']); geo.extend(rec['geo']); sysrows.extend(rec['system'])
            inventory.append(rec['inventory'])
            drawings[rec['drawing']]+=1
    for i,(name,path,part,group,annot) in enumerate(samples,1):
        if name in completed:
            continue
        offsets=tuple(map(len,(output,geo,sysrows)))
        drawing=''
        assert name in yolo,name
        frame=load_image_bgr(str(path))
        raw=detection_observations(frame,yolo[name])
        masks,p=frame_probabilities(study,frame,raw['objects'])
        methods,amb,guards,inner=variants(frame,raw,masks,p)
        nn=sum(1 for o in raw['objects'] for z in raw['objects'] if o['detection_id']<z['detection_id'] and
           iou([o[k] for k in BOX],[z[k] for k in BOX])>0)
        base=dict(image_id=name,partition=part,scene_group=group)
        if annot:
            win,polys=mask_group(frame,masks,annot)
            rows,geom=measure_development(study,frame,raw,annot,win,polys,methods,inner,amb,guards,base,boxes[name])
            output.extend(rows); geo.extend(geom)
            sort='conflict' if inner is not None and amb['O0'].any() else 'adjacent_box' if nn else 'isolated'
            if inner is not None and drawings[sort]<8:
                visual(HERE/'overlays'/f'{path.stem}.jpg',frame,win,inner,polys,methods,amb)
                drawings[sort]+=1
                drawing=sort
        elif inner is not None and amb['O0'].any() and drawings['unlabelled_conflict']<4:
            visual(HERE/'overlays'/f'{path.stem}_no_mask_truth.jpg',frame,inner,inner,{},methods,amb)
            drawings['unlabelled_conflict']+=1
            drawing='unlabelled_conflict'
        mapped=matched(annot,raw['objects'],.5) if annot else {}
        known_raw={q[0]['detection_id'] for q in mapped.values()}
        for obj in raw['objects']:
            if obj['detection_id'] not in known_raw:
                reason='NO_MASK_GROUND_TRUTH'
                for mode in METHODS:
                    output.append(base|dict(instance_id=f"det-{obj['detection_id']}",class_id='',label_family='unannotated',
                        detected_class=obj['class_id'],detection_id=obj['detection_id'],method=mode,
                        mask_ground_truth=reason,scoring_status=reason))
        if name in gt:
            g=gt[name]
            base_result=execute(study.native,frame,raw,reference_counts())
            sys=system(study,frame,raw,reference_counts(),methods,guards,base_result)
            for mode,(v,c,e) in sys.items():
                sysrows.append(system_row(name,'Train360_development',mode,v,c,e,g['ground_truth_label'],g['condition'],base_result[0])|
                               {'id0_truth':g['non_catalogue_count']})
        inventory.append(base|dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),labelled_instances=len(annot),
            scene_condition=gt[name]['condition'] if name in gt else 'size_development',
            candidate_boxes=len(raw['objects']),box_overlap_pairs=nn,mask_overlap_px=int(amb['O0'].sum()) if inner is not None else 0,
            polygon_id0=sum(r['class_id']==0 for r in annot)))
        state=dict(script_sha=sha(Path(__file__)),method_sha=sha(HERE/'ownership.py'),inventory=inventory[-1],
            output=output[offsets[0]:],geo=geo[offsets[1]:],system=sysrows[offsets[2]:],drawing=drawing)
        with checkpoint_log.open('a',encoding='utf-8') as f:
            f.write(json.dumps(state,ensure_ascii=False,allow_nan=False)+'\n')
        if i%10==0:
            print(f'Development {i}/{len(samples)}',flush=True)
    journal('development_inventory.csv',inventory)
    journal('per_instance_results.csv',output)
    journal('geometry_comparison.csv',geo)
    journal('instance_ownership_metrics.csv',summarize_mask(output))
    journal('development_system_per_image.csv',sysrows)
    journal('development_system.csv',summarize_system(sysrows))
    verify(hashes)
    save(HERE/'freeze.json',dict(protected=hashes,development_source_sha256={r['path']:r['sha256'] for r in inventory},
      development_results_sha256={name:sha(HERE/name) for name in ('per_instance_results.csv','geometry_comparison.csv',
      'instance_ownership_metrics.csv','development_system.csv','development_inventory.csv')},
      methods=list(METHODS),semantic_hole_exclusion=False,changed_cut_gate=dict(min_retained=.9,min_edge_fraction=.6,
          minimum_sobel=20.,seed_min_probability=.8,seed_min_distance_px=3,owner_margin=.15),
      val_fitting=False,stage3_accessed=False,model_trained=False))


def val():
    freeze=load(HERE/'freeze.json')
    verify(freeze['protected']|freeze['development_source_sha256'])
    assert all(sha(HERE/name)==h for name,h in freeze['development_results_sha256'].items())
    assert not (HERE/'val_receipt.json').exists()
    study,checkpoint=hardware()
    historical={r['image_id']:r for r in load(PRIOR/'val80/trace.json') if r['variant']=='B'}
    cases=load_cases(ORDERS)
    assert len(historical)==len(cases)==80
    truth={r['image_id']:r for r in read_csv(VAL/'ground_truth_images.csv')}
    hashes={r['image_id']:r['derived_sha256'] for r in read_csv(VAL.parents[1]/'manifests/provenance.csv') if r['kind']=='validation'}
    rows=[]
    log=HERE/'val_checkpoint.jsonl'
    if log.exists():
        for line in log.read_text(encoding='utf-8').splitlines():
            rec=json.loads(line)
            assert rec['freeze_sha256']==sha(HERE/'freeze.json')
            rows.extend(rec['rows'])
    done={r['image_id'] for r in rows}
    assert len(rows)==len(done)*len(METHODS)
    for i,case in enumerate(cases,1):
        name,counts=case['image_id'],case['expected_counts']
        if name in done:
            continue
        path=VAL/'images'/name
        assert path.resolve().parent==(VAL/'images').resolve() and sha(path)==hashes[name]
        frame=load_image_bgr(str(path))
        raw=study.native.detector.infer(frame,counts)
        orig=execute(study.native,frame,raw,counts)
        eligible=targets(raw,orig[0],orig[2],'B')
        if eligible:
            parts,p=frame_probabilities(study,frame,raw['objects'])
            modes,amb,guards,win=variants(frame,raw,parts,p)
        else:
            modes={m:{} for m in METHODS}; guards={m:{} for m in METHODS}
        scores=system(study,frame,raw,counts,modes,guards,orig)
        ref,capture,events=scores['O0']
        ref_hist=historical[name]
        assert ref['status']==ref_hist['final'] and ref['inspection']['decision_review_reasons']==ref_hist['reasons'],name
        assert int(capture.residual.sum())==ref_hist['residual_remaining'],name
        assert json.loads(json.dumps(events,allow_nan=False))==ref_hist['events'],name
        t=truth[name]
        for mode,(v,c,e) in scores.items():
            rows.append(system_row(name,'Val80',mode,v,c,e,t['ground_truth_label'],t['condition'],orig[0])|
                       dict(id0_truth=t['non_catalogue_count'],changed_input_masks=sum(
                          not np.array_equal(modes['O0'][k][1],modes[mode][k][1]) for k in modes[mode]
                          if k in {o['detection_id'] for o in eligible}),guard_abstentions=sum(
                          bool(guards[mode].get(o['detection_id'])) for o in eligible)))
        with log.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(freeze_sha256=sha(HERE/'freeze.json'),rows=rows[-len(METHODS):]),
                               ensure_ascii=False,allow_nan=False)+'\n')
        if i%10==0:
            print(f'Val80 {i}/80',flush=True)
    journal('val80_per_image.csv',rows)
    journal('system_regression.csv',summarize_system(rows))
    verify(freeze['protected']|freeze['development_source_sha256'])
    save(HERE/'val_receipt.json',dict(frames=80,o0_parity='status, reasons, residual and H3 events identical',
        validation_sha256=hashes, frozen_manifest_sha256=sha(HERE/'freeze.json'),gpu=torch.cuda.get_device_name(),
        val_fitting=False,final_stage3_test_accessed=False))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('develop','val'))
    (devel if parser.parse_args().phase=='develop' else val)()

"""Audit the two final P03 returns and merge approved instances only."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy.optimize import linear_sum_assignment

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from src.stage3.unet import annotations as db
from src.evaluator import iou
from scripts.stage3.unet.prepare_final_p03_handoff import overlay
from scripts.stage3.unet.create_splits import joined_groups

REG = db.ROOT/'data/stage3/unet'
PACK = db.ROOT/'outputs/unet_annotation_package'
OUT = db.ROOT/'outputs/stage3/unet/final_intake_20261206'
FIRST = db.ROOT/'batch_01_02_20261205'
HANDOFF = PACK/'P03_Stage3_Final_Annotation_Package'


def rectangles(j):
    return [s for s in j['shapes'] if s['shape_type']=='rectangle']


def contours(j):
    return [s for s in j['shapes'] if s['shape_type']=='polygon']


def align(base,returned):
    if not base:
        return {}
    scores=np.array([[iou(db.rectangle(a),db.rectangle(b)) for b in returned] for a in base])
    result={}
    for i,j in zip(*linear_sum_assignment(-scores)):
        score=scores[i,j]
        alternatives=[v for k,v in enumerate(scores[i]) if k!=j]
        if score>=.50 and score-max(alternatives,default=0)>=.10:
            result[i]=j
    return result


def associate(shapes, specs, boxes):
    found=defaultdict(list)
    ignored=[]
    for s in shapes:
        label=s['label']
        p=np.asarray(s['points'],float)
        if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():
            ignored.append(dict(label=label,group=s.get('group_id'),reason='INVALID_POINTS'))
            continue
        choices=[]
        for g,t in specs.items():
            family='washer' if 'washer' in t['family'] else 'screw'
            if label not in db.LABELS or not label.startswith(family+'_') or g not in boxes:continue
            box=np.asarray(boxes[g])
            pts_in=float(np.mean(((p>=box[:2]-16)&(p<=box[2:]+16)).all(axis=1)))
            outer_rect=np.r_[p.min(axis=0),p.max(axis=0)]
            min_overlap=.05 if label=='washer_inner' else (.06 if label=='screw_shaft' else .23)
            if pts_in>=.90 and iou(box,outer_rect)>=min_overlap:
                choices.append(g)
        declared=s.get('group_id')
        if declared in choices or len(choices)==1:
            found[declared if declared in choices else choices[0]].append(s)
        else:
            ignored.append(dict(label=label,group=s.get('group_id'),candidates=choices,reason='EXTRA_OR_AMBIGUOUS'))
    return found,ignored


def metrics(shapes,box,size,family,source,instance,policy):
    names=db.LABELS[:2] if 'washer' in family else db.LABELS[2:]
    issues=[]
    if Counter(s['label'] for s in shapes)!=Counter(names):return {},['MISSING_OR_AMBIGUOUS_POLYGON']
    pair={s['label']:s for s in shapes}
    for n,s in pair.items():
        try: db.polygon(s,size)
        except ValueError as exc: issues.append(f'{n}:{exc}')
    if issues:return {},issues
    outer,inner=(np.asarray(pair[n]['points'],float) for n in names)
    m1,m2=db.region_masks(outer,inner)
    diff=m2&(1-m1)
    pixels=int(diff.sum())
    fraction=pixels/int(m2.sum())
    dist=0.
    if pixels:dist=float(cv2.distanceTransform(1-m1,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[diff>0].max())
    overlap=float(m2.sum()/m1.sum())
    if box is None:
        gap=None; roi=False;issues.append('MISSING_BOX')
    else:
        a,b,c,d=box
        gap=max(0.,float(np.max(np.r_[[a,b]-outer,outer-[c,d]])))
        pad=.18*max(c-a,d-b)
        roi=gap<=pad
        if not roi:issues.append('ROI_CLIPS_CONTOUR')
    approved=False
    if pixels:
        known=policy.get(instance)
        approved=bool(names[0]=='screw_outer' and known and known['source_sha256']==source
                      and known['polygon_sha256']==db.screw_boundary_fingerprint(pair))
        if not approved and (names[0]=='washer_outer' or fraction>.01 or dist>8):
            issues.append('SIGNIFICANT_NESTING_CONFLICT')
    data=dict(outside_pixels=pixels,outside_pct=100*fraction,depth_px=dist,bbox_excess_px=gap,
              roi_encloses_outline=roi,inner_outer_area_ratio=overlap,approved_boundary=approved)
    return data,issues


def main():
    roots=sorted(db.ROOT.glob('P03_*20261206'))
    unchanged,modified=[{p.stem:p for p in f.rglob('*.json')} for f in roots]
    assert len(modified)==len(unchanged)==21 and set(modified)==set(unchanged)
    OUT.mkdir(exist_ok=True)
    for n in ('overlays','merged'):(OUT/n).mkdir(exist_ok=True)
    imgs={r['image_id']:r for r in db.read_csv(PACK/'annotation_manifest.csv')}
    stems={Path(n).stem:n for n in imgs}
    hist={p.stem:p for p in FIRST.rglob('*.json')}
    target_map=defaultdict(dict)
    for r in db.read_csv(PACK/'target_manifest.csv'):target_map[r['image_id']][int(r['polygon_group_id'])]=r
    tasks=db.read_csv(HANDOFF/'task_manifest.csv')
    updates={r['instance_id'] for r in tasks if r['batch_id'].startswith('01') and r['task_type']=='CORRECTION'}
    new={r['instance_id'] for r in tasks if r['task_type']=='NEW_ANNOTATION'}
    policy=db.approved_screw_boundaries()
    diffs=[];boxes_diff=[];polydiff=[];review=[];candidate=[];source_hashes={}; extras=[]
    names={*hist,*unchanged}
    assert len(names)==59 and len(new)==48 and len(updates)==4
    for stem in sorted(names):
        name=stems[stem]
        row=imgs[name]
        initial_path=PACK/row['package_annotation_path']
        package_im=PACK/row['package_image_path']
        raw_im=db.ROOT/row['original_image_path']
        for p in (initial_path,package_im,raw_im,hist.get(stem),modified.get(stem),unchanged.get(stem)):
            if p:source_hashes[db.reference(p)]=db.sha(p)
        assert source_hashes[db.reference(raw_im)]==row['source_sha256']
        assert source_hashes[db.reference(package_im)]==row['package_sha256']
        initial=db.read_json(initial_path)
        old=db.read_json(hist[stem]) if stem in hist else None
        u=db.read_json(unchanged[stem]) if stem in unchanged else None
        m=db.read_json(modified[stem]) if stem in modified else None
        size=(initial['imageWidth'],initial['imageHeight'])
        assert all(j['imagePath']==name and (j['imageWidth'],j['imageHeight'])==size and not j.get('imageData')
                   for j in (u,m,old) if j)
        full=target_map[name]
        specs={g:t for g,t in full.items() if old or f'{name}#{g}' in new}
        auth=rectangles(initial)
        box_auth={g:db.rectangle(auth[int(t['rectangle_number'])-1]).tolist()
                  for g,t in specs.items() if t['rectangle_number']}
        variant={}
        for tag,j in (('old',old),('unmodified',u),('modified',m)):
            if not j:continue
            rr=rectangles(j)
            matches=align(auth,rr)
            bb={g:db.rectangle(rr[matches[int(t['rectangle_number'])-1]]).tolist()
                for g,t in specs.items() if t['rectangle_number'] and int(t['rectangle_number'])-1 in matches}
            if not auth and len(rr)==len(specs)==1:
                bb[next(iter(specs))]=db.rectangle(rr[0]).tolist()
            # Existing instances use authority bounds to avoid swaps caused by the returned box.
            chosen,unused=associate(contours(j),specs,bb|box_auth)
            extras.extend(dict(image_id=name,version=tag,**x) for x in unused)
            variant[tag]=(rr,matches,bb,chosen)
        if u:
            ur,um,ub,up=variant['unmodified'];mr,mm,mb,mp=variant['modified']
            def polygon_signatures(j,fields):
                return Counter(json.dumps({k:s.get(k) for k in fields},sort_keys=True) for s in contours(j))
            diffs.append(dict(image_name=name,rectangle_unmodified=len(ur),rectangle_modified=len(mr),
                polygons_unmodified=len(contours(u)),polygons_modified=len(contours(m)),
                rectangle_equal=ur==mr,polygon_equal=contours(u)==contours(m),
                polygon_geometry_equal=polygon_signatures(u,('label','points'))==polygon_signatures(m,('label','points')),
                polygon_groups_equal=polygon_signatures(u,('label','points','group_id'))==polygon_signatures(m,('label','points','group_id')),
                shape_order_equal=u['shapes']==m['shapes'],extra_field_changes=[k for k in u.keys()|m.keys()
                if k!='shapes' and u.get(k)!=m.get(k)],class_counts_equal=Counter(s['label'] for s in u['shapes'])==Counter(s['label'] for s in m['shapes'])))
            base=auth or ur
            a,b=align(base,ur),align(base,mr)
            for idx,x in enumerate(base):
                if idx not in a or idx not in b:
                    boxes_diff.append(dict(image_name=name,rectangle_number=idx+1,group_id='',original=[],unmodified=[],modified=[],
                        delta=[],iou='',changed_fields='UNMATCHED',unmodified_contains='',modified_contains='',roi_before='',roi_after=''))
                    continue
                ua,ma=ur[a[idx]],mr[b[idx]]
                if ua==ma and (not auth or ua==x):continue
                ubx,mbx=map(db.rectangle,(ua,ma))
                gid=next((g for g,t in specs.items() if (t['rectangle_number'] and int(t['rectangle_number'])==idx+1) or (not auth and len(specs)==1)),None)
                # Compare coverage with the same contour on both boxes.
                poly=(up.get(gid) or mp.get(gid) or [])
                collect=lambda z:next((np.asarray(s['points']) for s in z if s['label'].endswith('_outer')),None)
                pts=collect(poly)
                if pts is None:
                    # An extra (out-of-task) object may nevertheless have a spatially unique outer contour.
                    options=[s for s in contours(u) if s['label'].endswith('_outer') and
                             iou(ubx,np.r_[np.asarray(s['points']).min(0),np.asarray(s['points']).max(0)])>=.45]
                    pts=collect(options) if len(options)==1 else None
                def measure(b):
                    if pts is None:return '', ''
                    gap=max(0.,float(np.max(np.r_[b[:2]-pts,pts-b[2:]])))
                    return round(gap,4),gap<=.18*max(b[2:]-b[:2])
                g1,r1=measure(ubx);g2,r2=measure(mbx)
                boxes_diff.append(dict(image_name=name,rectangle_number=idx+1,group_id=gid or '',
                    original=db.rectangle(x).tolist() if auth else [],unmodified=ubx.tolist(),modified=mbx.tolist(),
                    delta=(mbx-ubx).tolist(),iou=iou(ubx,mbx),changed_fields=' '.join(k for k in sorted(ua.keys()|ma.keys()) if ua.get(k)!=ma.get(k)),
                    unmodified_contains=g1,modified_contains=g2,roi_before=r1,roi_after=r2))
            for g in specs:
                pp=up.get(g,[]);qq=mp.get(g,[])
                if pp!=qq:
                    polydiff.append(dict(image_name=name,group_id=g,unmodified=[dict(label=s['label'],group=s.get('group_id'),points=s['points']) for s in pp],
                        modified=[dict(label=s['label'],group=s.get('group_id'),points=s['points']) for s in qq]))
        saved_shapes=[*auth]
        with Image.open(package_im) as im:
            for g,t in specs.items():
                iid=f'{name}#{g}'
                tag='unmodified' if iid in updates or iid in new else 'old'
                rr,mm,bb,pp=variant[tag]
                polys=pp.get(g,[])
                box=box_auth.get(g) or bb.get(g)
                box_status='ORIGINAL' if g in box_auth else 'P03_HUMAN_BOX'
                if g not in box_auth and box is not None:
                    if len(rr)!=1 or rr[0]['label']!=db.CLASSES[int(t['original_class_id'])]:
                        box=None;box_status='BLOCKED_BOX_CLASS'
                d,problems=metrics(polys,box,size,t['family'],row['source_sha256'],iid,policy)
                if iid in policy and not d.get('approved_boundary'):
                    problems.append('HISTORICAL_APPROVAL_HASH_MISMATCH')
                if box is not None and g not in box_auth:
                    saved_shapes.append(rr[0])
                normalized=[{**s,'group_id':g} for s in polys]
                assert len({s['label'] for s in normalized})==len(normalized) or problems
                saved_shapes+=normalized
                evidence=''
                if polys:
                    evidence=f'overlays/{stem}_g{g}.png'
                    if not (OUT/evidence).is_file():
                        overlay(im,{s['label']:s['points'] for s in polys},box,any('SELF_INTERSECTION' in p for p in problems)).save(OUT/evidence)
                review.append(dict(instance_id=iid,image_name=name,group_id=g,family=t['family'],class_id=t['original_class_id'],
                    source_version=tag,box_status=box_status,original_groups=[s.get('group_id') for s in polys],
                    geometry_status='HOLD' if problems else 'REVIEWED_GEOMETRY',problems=' | '.join(problems),
                    outside_pixels=d.get('outside_pixels',''),outside_pct=d.get('outside_pct',''),depth_px=d.get('depth_px',''),
                    bbox_excess_px=d.get('bbox_excess_px',''),roi_encloses_outline=d.get('roi_encloses_outline',''),
                    approved_boundary=d.get('approved_boundary',False),overlay=evidence))
                if not problems:
                    candidate.append(dict(instance_id=iid,group_id=g,family=t['family'],class_id=int(t['original_class_id']),
                        bbox=box,width=size[0],height=size[1],polygons={s['label']:s['points'] for s in polys},
                        raster_boundary_offset_px=d.get('depth_px',0),boundary_audit_status=db.BOUNDARY_STATUS if d.get('approved_boundary') else '',
                        **{k:row[k] for k in ('image_id','source_dataset','original_image_path','scene_group','scene_id','physical_object_id','pixel_sha256','source_sha256')},
                        returned_json=db.reference((unchanged if tag=='unmodified' else hist)[stem]),
                        batch_id='P03_final_20261206' if tag=='unmodified' else 'batch_01_02_20261205'))
        db.write_json(OUT/'merged'/f'{stem}.json',{**initial,'shapes':saved_shapes})
    assert len(review)==148 and all(db.sha(db.ROOT/p)==h for p,h in source_hashes.items())
    for n,r in [('version_diff',diffs),('rectangle_diff',boxes_diff),('polygon_diff',polydiff),('instance_audit',review)]:db.write_csv(OUT/(n+'.csv'),r)
    db.write_json(OUT/'unassigned_or_extra.json',extras)
    db.write_json(OUT/'source_hashes.json',source_hashes)
    db.write_json(OUT/'candidate_instances.json',candidate)
    print('geometry',len(candidate),Counter((r['source_version'],r['problems']) for r in review if r['problems']))
    print('rework',[(r['instance_id'],r['problems'],r['bbox_excess_px']) for r in review if r['instance_id'] in updates|{'H085.jpg#2'}])
    print('versions',sum(r['rectangle_equal'] is False for r in diffs),sum(r['polygon_equal'] is False for r in diffs))
    print('box gaps',[(r['image_name'],r['group_id'],r['unmodified_contains'],r['modified_contains'],r['changed_fields']) for r in boxes_diff])


if __name__=='__main__': main()

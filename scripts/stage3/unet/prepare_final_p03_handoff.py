"""Prepare the complete Stage 3 P03 handoff without changing source annotations."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.stage3.unet.prepare_screw_expansion import AUDIT, DATASET, NEW, PACK, RETURN, ROOT, db, image_probe
from src.evaluator import iou

OUT=PACK/'P03_Stage3_Final_Annotation_Package'
SECTIONS=('01_Batch01_02_Correction','02_Batch03_Existing_43','03_Batch03_Additional')
CLASSES={'washer':db.LABELS[:2],'screw':db.LABELS[2:]}


def dirs(folder):
    for n in ('images','annotations','visual_references'):
        (folder/n).mkdir(parents=True,exist_ok=True)


def sha_copy(source,dest,digest=None):
    shutil.copyfile(source,dest)
    assert db.sha(dest)==(digest or db.sha(source))


def overlay(im,points,box=None,mark=False):
    vals=np.concatenate([np.asarray(p,float) for p in points.values()]+([np.asarray(box).reshape(2,2)] if box else []))
    x,y=np.maximum(np.floor(vals.min(0))-20,0).astype(int)
    r,b=np.minimum(np.ceil(vals.max(0))+21,im.size).astype(int)
    pic=np.asarray(im.crop((x,y,r,b)).convert('RGB')).copy()
    if box:
        a,c=np.rint(np.asarray(box).reshape(2,2)-[x,y]).astype('int32')
        cv2.rectangle(pic,tuple(a),tuple(c),(255,230,50),2)
    for label,poly in points.items():
        coords=np.asarray(poly)-[x,y]
        cv2.polylines(pic,[np.rint(coords).astype('int32')],True,
                      (75,180,255) if label.endswith('outer') else (80,245,100),2,cv2.LINE_AA)
        if mark:
            p=coords
            for i,a in enumerate(p):
                v=p[(i+1)%len(p)]-a
                for k in range(i+2,len(p)-(i==0)):
                    c=p[k]; w=p[(k+1)%len(p)]-c
                    det=v[0]*w[1]-v[1]*w[0]
                    if abs(det)<1e-8: continue
                    d=c-a
                    t=(d[0]*w[1]-d[1]*w[0])/det
                    u=(d[0]*v[1]-d[1]*v[0])/det
                    if 0<=t<=1 and 0<=u<=1:
                        cv2.circle(pic,tuple(np.rint(a+t*v).astype(int)),6,(255,50,55),2)
    return Image.fromarray(pic)


def build_audit(images,targets):
    prior={(r['image_id'],r['group_id']):r for r in db.read_csv(AUDIT/'reaudit_cases.csv')}
    evidence=OUT/'quality_evidence'; evidence.mkdir()
    working=OUT/'merged_working'; working.mkdir()
    merged={}
    audit=[]
    boxes=[]
    sealed={}
    for ret in sorted(RETURN.rglob('*.json')):
        j=db.read_json(ret)
        name=j['imagePath']
        row=images[name]
        initial=PACK/row['package_annotation_path']
        old=db.read_json(initial)
        image=PACK/row['package_image_path']
        for path in (initial,ret,image):
            sealed[db.reference(path)]=db.sha(path)
        assert sealed[db.reference(image)]==row['package_sha256']
        raw=[s for s in j['shapes'] if s['shape_type']=='rectangle']
        authority=old['shapes'] if old['shapes'] else raw
        assert all(s['shape_type']=='rectangle' for s in authority)
        assignments={}
        blocked=False
        if old['shapes']:
            for i,o in enumerate(authority):
                possibilities=[k for k,r in enumerate(raw) if o['label']==r['label'] and iou(db.rectangle(o),db.rectangle(r))>=.98]
                if len(possibilities)!=1:
                    blocked=True
                else:
                    assignments[i]=possibilities[0]
            if len(set(assignments.values()))!=len(authority) or len(raw)!=len(authority):
                blocked=True
        else:
            assignments=dict(enumerate(range(len(raw))))
        polys=[s for s in j['shapes'] if s['shape_type']!='rectangle']
        # Keep the returned shapes byte-for-value in JSON, including flagged evidence.
        work={**j,'shapes':j['shapes'] if blocked else [*authority,*polys]}
        db.write_json(working/ret.name,work)
        merged[name]=work
        for idx,o in enumerate(authority):
            if idx not in assignments: continue
            rr=raw[assignments[idx]]
            if rr!=o:
                boxes.append(dict(image_name=name,rectangle_number=idx+1,original=o['points'],returned=rr['points'],
                    coordinate_delta=(np.asarray(rr['points'])-np.asarray(o['points'])).tolist(),
                    merged=o['points'] if not blocked else '',fields_changed=' '.join(sorted(k for k in rr.keys()|o.keys() if rr.get(k)!=o.get(k))),
                    status='BLOCKED' if blocked else 'RESTORED'))
        with Image.open(image) as im:
            assert im.size==(j['imageWidth'],j['imageHeight'])==(old['imageWidth'],old['imageHeight'])
            assert old['imagePath']==image.name and not j.get('imageData')
            for t in targets[name]:
                gid=t['polygon_group_id']; g=int(gid)
                expected=CLASSES['washer' if 'washer' in t['family'] else 'screw']
                group=[s for s in polys if s.get('group_id')==g]
                idx=int(t['rectangle_number'])-1 if t['rectangle_number'] else 0
                rect=authority[idx] if idx<len(authority) else None
                bbox=db.rectangle(rect).tolist() if rect else None
                bad=[];pts={};duplicate_points=0
                if blocked: bad.append('BLOCKED_RECTANGLE_ASSOCIATION')
                if rect and rect['label']!=db.CLASSES[int(t['original_class_id'])]: bad.append('BLOCKED_CLASS_ASSOCIATION')
                if [s['label'] for s in group].count(expected[0])!=1 or [s['label'] for s in group].count(expected[1])!=1 or len(group)!=2:
                    bad.append('BLOCKED_POLYGON_ASSOCIATION')
                for s in group:
                    p=np.asarray(s['points'])
                    duplicate_points+=len(p)-len(np.unique(p,axis=0))
                    pts[s['label']]=s['points']
                    try:
                        if s['shape_type']!='polygon': raise ValueError('NOT_POLYGON')
                        db.polygon(s,im.size)
                    except ValueError as exc: bad.append(f"{s['label']}:{exc}")
                n=pct=depth=outer_excess=area_ratio=''
                if len(pts)==2 and not any('ASSOCIATION' in e for e in bad):
                    a,b=(np.asarray(pts[l]) for l in expected)
                    outer,inner=db.region_masks(a,b)
                    extra=inner&(1-outer)
                    n=int(extra.sum());pct=round(100*n/max(1,int(inner.sum())),6)
                    area_ratio=round(float(inner.sum())/max(1,int(outer.sum())),5)
                    depth=round(float(cv2.distanceTransform(1-outer,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[extra>0].max()),4) if n else 0
                    if bbox:
                        outer_excess=round(max(0,float(np.max(np.r_[np.asarray(bbox[:2])-a,a-np.asarray(bbox[2:])]))),4)
                key=f'{Path(name).stem}_g{gid}'
                overlay(im,pts,bbox,any('SELF_INTERSECTION' in e for e in bad)).save(evidence/f'{key}.png')
                before=prior.get((name,gid),{})
                audit.append(dict(image_name=name,group_id=gid,original_class=t['original_class_id'],family=t['family'],
                    original_rectangle_number=t['rectangle_number'],rectangle_status='BLOCKED' if blocked else
                        ('MISSING' if rect is None else ('ORIGINAL_RESTORED' if idx in assignments and authority[idx]!=raw[assignments[idx]] else
                        ('ORIGINAL_MATCH' if old['shapes'] else 'P03_SPECIALTY_BOX'))),
                    outside_pixels=n,outside_pct=pct,depth_px=depth,inner_outer_ratio=area_ratio,
                    bbox_excess_px=outer_excess,duplicate_vertices=duplicate_points,geometry_problems=' | '.join(bad),
                    previous_audit_status=before.get('geometry_status','V1_ACCEPTED'),overlay=f'quality_evidence/{key}.png'))
    assert len(audit)==100
    db.write_csv(OUT/'all_targets_audit.csv',audit)
    db.write_csv(OUT/'bbox_recovery.csv',boxes)
    db.write_json(OUT/'protected_source_hashes.json',sealed)
    return audit


def choose_extra(images,targets):
    inv=db.read_csv(NEW/'candidate_inventory.csv')
    assert len(inv)==422
    original=db.read_csv(NEW/'image_manifest.csv')
    prev=db.read_csv(DATASET/'image_registry.csv')
    blocked={r['image_id'] for r in original+prev}
    old_physical={r['physical_object_id'] for r in original+prev if r['source_dataset']=='train'}-{'UNKNOWN'}
    _,special=db.allowed_sources()
    provenance=db.read_csv(db.DATA/'manifests/provenance.csv')
    forbidden={r[k] for r in provenance if r['kind'] in ('validation','stage2_test','size_retained_scene_validation','ruler')
                for k in ('source_sha256','derived_sha256')}
    oracle={p.stem for p in (ROOT/'geometry_oracle_15JSON').glob('*.json')}
    pools=defaultdict(list)
    for r in inv:
        n=r['image_id']; ts=targets[n]
        if (n in special and n not in blocked and Path(n).stem not in oracle and len(ts)==1 and
                'screw' in ts[0]['family'] and r['source_sha256'] not in forbidden and
                special[n]['image_path']==r['source_path'] and special[n]['physical_sample_id'] not in old_physical):
            pools[r['physical_object_id']].append(n)
    rows=[images[r['image_id']] for r in inv]+[images[n] for n in sorted(blocked)]
    with ThreadPoolExecutor(4) as pool:
        phashes=dict(zip([r['image_id'] for r in rows],pool.map(image_probe,rows)))
    picked=[]
    rejected=[]
    bad_pixels={images[n]['pixel_sha256'] for n in blocked}
    for specimen,options in sorted(pools.items()):
        best=[]
        for n in options:
            row=images[n]
            d=min((phashes[n]^phashes[o]).bit_count() for o in blocked|set(picked))
            if d<=8 or row['pixel_sha256'] in bad_pixels:
                rejected.append(dict(image_name=n,specimen=specimen,status='NEAR_OR_EXACT_PRIOR',min_hamming=d))
                continue
            # Existing detector ROI is only an indicator for ranking a centered, visible sample.
            info=special[n]
            det=__import__('ast').literal_eval(info['detector_objects'] or '[]')
            if len(det)!=1 or info['roi_error']:
                rejected.append(dict(image_name=n,specimen=specimen,status='VISIBILITY_UNCONFIRMED',min_hamming=d))
                continue
            o=det[0]
            margins=min(o['xmin'],o['ymin'],int(info['width'])-o['xmax'],int(info['height'])-o['ymax'])
            best.append((min(d,24), min(margins,700),o['score'],n))
        if best:
            n=max(best)[-1];picked.append(n)
            bad_pixels.add(images[n]['pixel_sha256'])
            rejected.extend(dict(image_name=x[-1],specimen=specimen,status='SELECTED' if x[-1]==n else 'SAME_SPECIMEN_REDUNDANT',
                                 min_hamming=x[0]) for x in best)
    db.write_csv(OUT/'additional_selection_log.csv',rejected)
    return [r['image_id'] for r in original],picked


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    images={r['image_id']:r for r in db.read_csv(PACK/'annotation_manifest.csv')}
    targets=defaultdict(list)
    for t in db.read_csv(PACK/'target_manifest.csv'):
        targets[t['image_id']].append(t)
    build_audit(images,targets)
    old,new=choose_extra(images,targets)
    db.write_json(OUT/'selection.json',dict(existing=old,additional=new))
    print('Additional',new)

def deliver():
    rows=db.read_csv(OUT/'all_targets_audit.csv')
    images={r['image_id']:r for r in db.read_csv(PACK/'annotation_manifest.csv')}
    targets=defaultdict(list)
    for t in db.read_csv(PACK/'target_manifest.csv'):
        targets[t['image_id']].append(t)
    selected=db.read_json(OUT/'selection.json')
    selected['additional']=list(dict.fromkeys([*selected['additional'],'G14.jpg']))
    db.write_json(OUT/'selection.json',selected)
    tasks=[]
    physical=[]
    before={(r['image_id'],r['group_id']):r for r in db.read_csv(AUDIT/'reaudit_cases.csv')}
    accepted_boundaries=db.approved_screw_boundaries()
    section_names={key:OUT/key for key in SECTIONS}
    for folder in section_names.values(): dirs(folder)
    def add(name,t,section,kind,action,priority,prev,notes):
        item=images[name];g=t['polygon_group_id']
        identity=item['physical_object_id']
        cid=t['original_class_id']
        record=dict(batch_id=section,image_name=name,instance_id=f'{name}#{g}',original_class=cid,group_id=g,
            scene_group=item['scene_group'],physical_object_id=identity,task_type=kind,required_action=action,
            priority=priority,previous_audit_status=prev,
            annotation_status=db.BOUNDARY_STATUS if f'{name}#{g}' in accepted_boundaries else 'PENDING',
            review_notes=notes,
            original_image_path=item['original_image_path'],original_annotation_path=item['original_annotation_path'])
        tasks.append(record)
        if 'screw' in t['family']:
            physical.append(dict(image_name=name,instance_id=record['instance_id'],original_class=cid,screw_type=t['family'],
                physical_object_id=identity,scene_group=item['scene_group'],capture_condition=item['condition'],
                object_identity_status='P02_MAPPING_REQUIRED' if identity=='UNKNOWN' else 'SPECIALTY_MANIFEST',
                measurement_available='NOT_RECORDED',notes=notes,batch_id=section,
                partition_use='HOLD_FOR_GROUP_REVIEW' if identity=='UNKNOWN' else 'DEVELOPMENT_CANDIDATE'))
    correction_names=set()
    for r in rows:
        name=r['image_name'];g=r['group_id'];key=f'{Path(name).stem}_g{g}'
        t=next(t for t in targets[name] if t['polygon_group_id']==g)
        problem=r['geometry_problems']; notes='';priority='NONE'
        if 'BLOCKED' in problem:
            kind='REVIEW';action='核实实例对应关系，暂时隔离。';priority='HIGH';notes='BLOCKED'
        elif 'SELF_INTERSECTION' in problem:
            kind='CORRECTION';action='重描存在自交的螺杆 Polygon，保持原框和其他 Polygon。';priority='HIGH';notes=problem
        elif r['rectangle_status']=='MISSING':
            kind='CORRECTION';action='根据原图对小垫圈补画 non_catalogue 矩形，使用组号 1。保留已有两条 Polygon。';priority='HIGH'
        elif key=='H085_g2':
            kind='REVIEW';action='检查头部下缘与原框的关系，原框保持冻结，如实确认外缘。';priority='MEDIUM';notes='头部可见黑色边缘部分在原框下方，疑似框偏紧，禁止缩小 Polygon。'
        elif f'{name}#{g}' in accepted_boundaries:
            kind='NO_CHANGE';action='保留原 Polygon 和坐标。'
            r['boundary_audit_status']=db.BOUNDARY_STATUS
            notes='用户批准共边容差，原 Polygon 保留。'
        else:
            kind='NO_CHANGE';action='保留现有 Polygon。'
            if before.get((name,g),{}).get('outside_pixels'):
                notes='轻微公共边缘描边差，未观察到明显轮廓语义错误。'
            if r['rectangle_status']=='ORIGINAL_RESTORED':
                notes+=' 原框已从 initial JSON 精确恢复。'
        r.setdefault('boundary_audit_status','')
        r['final_task_type']=kind;r['final_findings']=notes
        add(name,t,SECTIONS[0],kind,action,priority,r['previous_audit_status'],notes)
        if kind!='NO_CHANGE':
            correction_names.add(name)
    for name in sorted(correction_names):
        item=images[name]
        folder=section_names[SECTIONS[0]]
        source=PACK/item['package_image_path']
        sha_copy(source,folder/'images'/name,item['package_sha256'])
        j=db.read_json(OUT/'merged_working'/Path(name).with_suffix('.json').name)
        db.write_json(folder/'annotations'/Path(name).with_suffix('.json').name,{**j,'imagePath':'../images/'+name})
        for r in rows:
            if r['image_name']==name and r['final_task_type']!='NO_CHANGE':
                path=OUT/r['overlay']
                sha_copy(path,folder/'visual_references'/path.name)
    for section,key in zip(SECTIONS[1:],('existing','additional')):
        folder=section_names[section]
        for name in selected[key]:
            r=images[name];source=PACK/r['package_image_path']
            sha_copy(source,folder/'images'/name,r['package_sha256'])
            j=db.read_json(PACK/r['package_annotation_path'])
            db.write_json(folder/'annotations'/Path(name).with_suffix('.json').name,{**j,'imagePath':'../images/'+name})
            with Image.open(source) as im:
                thumb=im.copy();thumb.thumbnail((700,700));sx,sy=thumb.width/im.width,thumb.height/im.height
            draw=ImageDraw.Draw(thumb)
            for t in targets[name]:
                if 'screw' not in t['family']: continue
                if t['bbox_xyxy']:
                    box=json.loads(t['bbox_xyxy']);l,top,rr,b=[v*s for v,s in zip(box,[sx,sy,sx,sy])]
                    draw.rectangle((l,top,rr,b),outline='cyan',width=2)
                    draw.text((l,max(0,top-14)),f'g{t["polygon_group_id"]} ID{t["original_class_id"]}',fill='white',stroke_width=1,stroke_fill='black')
                    action='保留原框，补画 screw_outer 和 screw_shaft。'
                else:
                    draw.text((8,6),'Single recorded specimen; confirm and draw human box first',fill='white',stroke_width=1,stroke_fill='black')
                    action='核对专项样件标签后补画真实人工框，再画两条同组 Polygon。'
                notes=('多种 ID0 同图，指定 G14 螺钉的确切规格及实物编号待核。' if name=='G14.jpg' else
                       ('补足每类一件可追溯专项实物的单件视图。' if not t['bbox_xyxy'] else '真实实物编号待 P02 核实。'))
                add(name,t,section,'NEW_ANNOTATION',action,'HIGH' if key=='additional' else 'NORMAL','UNANNOTATED',notes)
            thumb.save(folder/'visual_references'/Path(name).with_suffix('.png').name)
    db.write_csv(OUT/'all_targets_audit.csv',rows)
    db.write_csv(OUT/'task_manifest.csv',tasks)
    db.write_csv(OUT/'physical_object_mapping.csv',physical)
    # Keep the source-linked 422-image inventory alongside the incremental decisions.
    sha_copy(NEW/'candidate_inventory.csv',OUT/'batch03_inventory.csv')
    print('sections',Counter((t['batch_id'],t['task_type']) for t in tasks))
    print('images',[(f.name,len(list((f/'images').iterdir()))) for f in section_names.values()])
    print('additional classes',Counter(t['original_class'] for t in tasks if t['batch_id']==SECTIONS[2]))

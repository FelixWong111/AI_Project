"""Read-only geometry re-audit and independently versioned screw annotation packet."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import itertools
import json
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.stage3.unet import annotations as db

ROOT=db.ROOT
PACK=ROOT/'outputs/unet_annotation_package'
AUDIT=ROOT/'docs/stage3/unet/batch01_02_reaudit'
RETURN=ROOT/'batch_01_02_20261205'
NEW=PACK/'batch_03_screw_expansion_20261205'
DATASET=ROOT/'data/stage3/unet/dataset_v001'
REMAINING='batch_03_remaining'
KEYS=('legal_long_screw','legal_thick_screw','legal_thin_screw','id0_screw')


def overlays(images):
    AUDIT.mkdir()
    (AUDIT/'overlay_visualizations').mkdir()
    returned={p.name:p for p in RETURN.rglob('*.json')}
    cases=[]
    old=db.read_csv(DATASET/'annotation_audit.csv')
    rejected={(r['image_id'],r['group_id']) for r in old if r['status']=='EXCLUDED'}
    assert len(rejected)==43
    for r in (r for r in old if r['status']=='EXCLUDED'):
        name=r['image_id']
        group=int(r['group_id'])
        item=images[name]
        p=returned[Path(name).with_suffix('.json').name]
        annotation=db.read_json(p)
        source=db.read_json(PACK/item['package_annotation_path'])
        polygons={s['label']:s for s in annotation['shapes'] if s['shape_type']=='polygon' and s.get('group_id')==group}
        rects=[s for s in annotation['shapes'] if s['shape_type']=='rectangle']
        def box(points):
            a=np.asarray(points)
            return np.r_[a.min(0),a.max(0)].tolist()
        old_box=box(source['shapes'][group-1]['points']) if source['shapes'] else []
        new_box=box(rects[group-1]['points']) if len(rects)>=group else []
        row=dict(case_id=f'{Path(name).stem}_g{group}',image_id=name,group_id=group,primary_v1_reason=r['reason'],
                 p03_original_json=db.reference(p),initial_json=item['package_annotation_path'],
                 source_image=item['original_image_path'],old_box=old_box,new_box=new_box,
                 outer_pixels='',shaft_pixels='',outside_pixels='',outside_pct='',max_outside_px='',
                 geometry_status='',visual_judgment='',p03_action='',overlay='')
        if r['reason'].startswith('CHILD_OUTSIDE_OUTER'):
            a,b=[np.asarray(polygons[k]['points'],dtype=float) for k in ('screw_outer','screw_shaft')]
            lo=np.floor(np.minimum(a.min(0),b.min(0))).astype(int)
            outer,shaft=db.region_masks(a,b)
            outside=shaft & (1-outer)
            n=int(outside.sum())
            dist=cv2.distanceTransform(1-outer,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            depth=float(dist[outside>0].max())
            pct=100*n/int(shaft.sum())
            assert abs(depth-float(r['reason'].split('(')[1].split()[0]))<.02
            margin=24
            l,t=np.maximum(0,lo-margin)
            rr,bb=np.minimum([annotation['imageWidth'],annotation['imageHeight']],lo+np.array(outer.shape[::-1])+margin)
            with Image.open(ROOT/item['original_image_path']) as im:
                rgb=np.asarray(im.crop((l,t,rr,bb)).convert('RGB')).copy()
            preview=rgb.copy()
            y,x=lo-[l,t]
            view=preview[x:x+outer.shape[0],y:y+outer.shape[1]]
            view[outside.astype(bool)]=[255,20,35]
            for points,color in ((a,(44,115,255)),(b,(9,230,104))):
                cv2.polylines(preview,[np.rint(points-[l,t]).astype(np.int32)],True,color,1,cv2.LINE_AA)
            view[outside.astype(bool)]=[255,20,35]
            h,w=rgb.shape[:2]
            sheet=Image.new('RGB',(2*w,h+42),'white')
            sheet.paste(Image.fromarray(rgb),(0,42));sheet.paste(Image.fromarray(preview),(w,42))
            ImageDraw.Draw(sheet).text((6,7),f'{row["case_id"]} | {n} px | {pct:.3f}% | depth {depth:.2f} px\\nRaw / outer blue, shaft green, outside red',fill='black')
            path=AUDIT/'overlay_visualizations'/f'{row["case_id"]}.png'
            sheet.save(path)
            row.update(outer_pixels=int(outer.sum()),shaft_pixels=int(shaft.sum()),outside_pixels=n,
                       outside_pct=round(pct,6),max_outside_px=round(depth,4),geometry_status='CONTAINMENT_VIOLATION',
                       overlay=path.relative_to(AUDIT).as_posix())
        elif 'SELF_INTERSECTION' in r['reason']:
            bad=[]
            for label,piece in polygons.items():
                try: db.polygon(piece,(annotation['imageWidth'],annotation['imageHeight']))
                except ValueError as exc: bad.append(f'{label}: {exc}')
            assert bad
            row.update(geometry_status='REWORK',visual_judgment='；'.join(bad),p03_action='重画自交轮廓，保持原框。')
        elif 'COORDINATES' in r['reason']:
            assert old_box!=new_box and source['shapes'][group-1]['label']==rects[group-1]['label']
            row.update(geometry_status='REWORK',visual_judgment='原框坐标确有改动，类别一致。',
                       p03_action='恢复原任务包矩形的原始坐标，并复核两个 Polygon。')
        elif 'EXCEEDS' in r['reason']:
            x1,y1,x2,y2=new_box
            a=np.asarray(polygons['screw_outer']['points'])
            gap=float(np.max(np.r_[[x1,y1]-a,a-[x2,y2]]))
            row.update(geometry_status='MANUAL_REVIEW',visual_judgment=f'整钉轮廓超原框 {gap:.2f} px。',
                       p03_action='对照照片判断原框偏紧或轮廓过画；保留原框并报告，禁止自行修改。')
        else:
            assert not rects and len(polygons)==2
            row.update(geometry_status='REWORK',visual_judgment='两条轮廓存在，人工框为零。',
                       p03_action='确认小垫圈后补画 non_catalogue 人工矩形框，保留已画轮廓。')
        cases.append(row)
    db.write_csv(AUDIT/'reaudit_cases.csv',cases)
    correction=AUDIT/'batch01_02_revision_v2_pending'
    for p in sorted(RETURN.rglob('*.json')):
        if p.stem not in {Path(x['image_id']).stem for x in cases}:
            continue
        dest=correction/p.relative_to(RETURN)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dest)
        im=next(v for k,v in images.items() if Path(k).stem==p.stem)
        source=PACK/im['package_image_path']
        shutil.copyfile(source,dest.parent/source.name)
    return cases


def image_probe(row):
    source=ROOT/row['original_image_path']
    delivered=PACK/row['package_image_path']
    assert db.sha(source)==row['source_sha256'] and db.sha(delivered)==row['package_sha256']
    with Image.open(delivered) as im:
        im.draft('RGB',(320,320))
        gray=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),np.float32)
    f=cv2.dct(gray)[:8,:8].ravel()[1:]
    return sum(int(v)<<i for i,v in enumerate(f>np.median(f)))


def expansion(images, targets):
    remaining=[r for r in images.values() if r['batch']==REMAINING]
    assert len(remaining)==422
    by_image=defaultdict(list)
    for t in targets:
        if t['batch']==REMAINING and t['family'] in KEYS:
            by_image[t['image_id']].append(t)
    train,special=db.allowed_sources()
    prov=db.read_csv(db.DATA/'manifests/provenance.csv')
    prohibited={r[k] for r in prov if r['kind'] in ('validation','stage2_test','size_retained_scene_validation','ruler')
                for k in ('derived_sha256','source_sha256')}
    old={r['image_id'] for r in db.read_csv(DATASET/'image_registry.csv')}
    old_hash={r['pixel_sha256'] for r in images.values() if r['image_id'] in old}
    oracle={p.stem for p in (ROOT/'geometry_oracle_15JSON').glob('*.json')}
    with ThreadPoolExecutor(4) as pool:
        hashes=dict(zip([r['image_id'] for r in remaining],pool.map(image_probe,remaining)))
    parents={i:i for i in hashes}
    def find(i):
        while i!=parents[i]:
            i=parents[i]
        return i
    def merge(i,j):
        a,b=sorted([find(i),find(j)])
        parents[b]=a
    groups={}
    for r in remaining:
        i=r['image_id']
        for k in ('scene_group','physical_object_id','pixel_sha256'):
            v=r[k]
            if v and v!='UNKNOWN':
                merge(i,groups.setdefault((k,v),i))
    near=[]
    for i,j in itertools.combinations(hashes,2):
        dist=(hashes[i]^hashes[j]).bit_count()
        if dist<=8:
            merge(i,j)
            near.append(dict(image_a=i,image_b=j,phash_hamming=dist))
    verified_hash=set()
    eligible=[]
    inventory=[]
    for r in remaining:
        i=r['image_id']
        ts=by_image[i]
        scope=(i in train if r['source_dataset']=='train' else i in special)
        box_count=sum(bool(t['bbox_xyxy']) for t in ts)
        reason='ELIGIBLE'
        if not scope or r['source_sha256'] in prohibited or Path(i).stem in oracle or i in old or r['pixel_sha256'] in old_hash:
            reason='BLOCKED_SOURCE_OR_PRIOR_IMAGE'
        elif not ts:
            reason='NO_SCREW'
        elif not box_count:
            reason='NO_HUMAN_BOX'
        elif box_count!=len(ts):
            reason='PARTIAL_BOXES'
        elif r['pixel_sha256'] in verified_hash:
            reason='EXACT_DUPLICATE'
        else:
            eligible.append(r)
            verified_hash.add(r['pixel_sha256'])
        c=Counter(t['family'] for t in ts)
        inventory.append(dict(image_id=i,source_dataset=r['source_dataset'],source_path=r['original_image_path'],
            source_sha256=r['source_sha256'],pixel_sha256=r['pixel_sha256'],scene_group=r['scene_group'],
            physical_object_id=r['physical_object_id'],condition=r['condition'],conservative_group=find(i),
            **{k:c[k] for k in KEYS},screw_instances=len(ts),existing_boxes=box_count,missing_boxes=len(ts)-box_count,decision=reason))
    wanted=dict(zip(KEYS,(11,10,10,11)))
    chosen=[]
    used=set()
    counts=Counter()
    conditions=Counter()
    for _ in range(14):
        options=[]
        for r in eligible:
            i=r['image_id']
            if find(i) in used or i in {x['image_id'] for x in chosen}:
                continue
            ts=by_image[i]
            if len(ts)+sum(counts.values())>48:
                continue
            # Include only clearly attributed catalogue classes and ID0 screws with source subtype.
            if any(t['family']=='id0_screw' and t['source_nominal_spec']!='M4x40_screw' for t in ts):
                continue
            local=Counter(t['family'] for t in ts)
            n=min(((hashes[i]^hashes[x['image_id']]).bit_count() for x in chosen),default=24)
            deficit=sum(min(v,max(0,wanted[k]-counts[k]))*(1.4 if k in ('id0_screw','legal_long_screw') else 1) for k,v in local.items())
            weight=1.7*deficit + min(n,24)*.10 + 2/(1+conditions[r['condition']])
            if r['condition'] in ('crowded','edge'):
                weight+=.7
            options.append((weight,i,r,local))
        if not options:
            break
        _,i,r,local=max(options,key=lambda x:(x[0],x[1]))
        chosen.append(r);used.add(find(i));counts.update(local);conditions[r['condition']]+=1
        if sum(counts.values())>=42 and min(counts.values())>=6:
            break
    NEW.mkdir()
    for folder in ('images','annotations','visual_references'):
        (NEW/folder).mkdir()
    selected=[]
    picked=[]
    for r in chosen:
        i=r['image_id']
        ts=by_image[i]
        delivery=PACK/r['package_image_path']
        dest=NEW/'images'/Path(i).name
        shutil.copyfile(delivery,dest)
        assert db.sha(dest)==r['package_sha256']
        original=db.read_json(PACK/r['package_annotation_path'])
        raw=db.read_json(ROOT/r['original_annotation_path'])
        assert original['shapes']==raw['shapes'] and not original.get('imageData')
        ann=dest.with_suffix('.json').name
        out={**original,'imagePath':f'../images/{dest.name}'}
        db.write_json(NEW/'annotations'/ann,out)
        with Image.open(dest) as im:
            assert list(im.size)==[out['imageWidth'],out['imageHeight']]
            assert not im.getexif().get(34853)
            scale=680/max(im.size)
            thumb=im.copy();thumb.thumbnail((680,680))
        draw=ImageDraw.Draw(thumb)
        for t in ts:
            idx=int(t['rectangle_number'])-1
            rect=original['shapes'][idx]
            assert np.allclose(db.rectangle(rect),json.loads(t['bbox_xyxy']))
            assert rect['label']==db.CLASSES[int(t['original_class_id'])]
            l,top,x2,y2=[float(x)*scale for x in json.loads(t['bbox_xyxy'])]
            draw.rectangle((l,top,x2,y2),outline='#00f0ff',width=2)
            draw.text((l,max(1,top-14)),f"g{t['polygon_group_id']} ID{t['original_class_id']}",fill='white',stroke_fill='black',stroke_width=1)
            selected.append({**t,'original_batch':t['batch'],'batch':NEW.name,
                'physical_type':'screw','scene_group':r['scene_group'],'physical_object_id':r['physical_object_id'],
                'condition':r['condition'],'source_dataset':r['source_dataset'],'original_image_path':r['original_image_path']})
        thumb.save(NEW/'visual_references'/f'{dest.stem}.png')
        picked.append({**r,'package_image_path':f'images/{i}','package_annotation_path':f'annotations/{ann}',
                       'conservative_group':find(i),'screw_targets':len(ts),'batch':NEW.name})
    for r in inventory:
        if r['image_id'] in {x['image_id'] for x in chosen}:
            r['decision']='SELECTED'
        elif r['decision']=='ELIGIBLE':
            r['decision']='HOLD_BACK_NEAR_OR_GROUP' if r['conservative_group'] in used else 'HOLD_BACK_QUOTA_OR_UNCERTAIN_SPEC'
    db.write_csv(NEW/'image_manifest.csv',picked)
    db.write_csv(NEW/'target_manifest.csv',selected)
    db.write_csv(NEW/'candidate_inventory.csv',inventory)
    db.write_csv(NEW/'near_duplicate_candidates.csv',near,('image_a','image_b','phash_hamming'))
    db.write_json(NEW/'verification.json',dict(candidates=len(remaining),selected_images=len(chosen),selected_instances=sum(counts.values()),
        target_types=counts,selected_conditions=conditions,known_selected_specimens=sorted({r['physical_object_id'] for r in chosen}-{ 'UNKNOWN' }),
        eligible_source_images=len(eligible),excluded=Counter(r['decision'] for r in inventory),
        unique_batches=True,forbidden_sources_loaded=False,stage3_reserved='NOT_ACCESSED',approved_copies_sha256_verified=True,
        known_shared_exact_pixels_with_v001=0,near_candidates=len(near)))
    return picked


if __name__=='__main__':
    images={r['image_id']:r for r in db.read_csv(PACK/'annotation_manifest.csv')}
    if sys.argv[1]=='audit':
        overlays(images)
    else:
        expansion(images,db.read_csv(PACK/'target_manifest.csv'))

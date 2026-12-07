"""Check source images, raw annotations, and the unchanged 90-scene evaluation roster."""
from collections import Counter
from pathlib import Path
from shutil import copyfile
import sys

import cv2
import numpy as np

from run import (DATA, GT, HERE, REFERENCE, ROOT, SEALED, key, load, load_cases, load_image_bgr, read_csv,
                 reserved_images, save, sha, source_truth, unique, write_csv)

OLD = HERE.parent/'unet/reserved90_comparison'


def normalized_box(points):
    (x1,y1),(x2,y2)=points
    return (min(x1,x2),min(y1,y2),max(x1,x2),max(y1,y2))


def sheets(out, imgs):
    directory=HERE/'local_annotation_review'
    directory.mkdir(exist_ok=True)
    for i in range(0,len(imgs),15):
        group=imgs[i:i+15]
        montage=np.vstack([np.hstack(group[j:j+5]) for j in range(0,len(group),5)])
        ok, data=cv2.imencode('.jpg',montage)
        assert ok
        data.tofile(str(directory/f'{i//15+1:02}.jpg'))


def audit():
    for name in ('reference','improved'):
        assert (HERE/f'frozen_{name}_manifest.json').is_file()
    frozen=load(SEALED/'audit/freeze_20261126.json')
    source=unique(read_csv(SEALED/'manifests/dataset_manifest.csv'))
    gts,objects=source_truth(GT)
    ords=SEALED/'configs/expected_counts_stage3_test.json'
    orders=unique(load_cases(ords))
    original_split=SEALED/'splits/stage3_test.csv'
    splits=unique(read_csv(original_split))
    refs=read_csv(DATA/'manifests/provenance.csv')
    inventory={r['sha256']:r for r in load(SEALED/'audit/image_inventory.json')}
    class_map=load(DATA/'manifests/class_mapping.json')['official_to_name']
    classes={label:idx for idx,label in class_map.items()}
    native_boxes=('xmin','ymin','xmax','ymax')
    orig_gt=unique(read_csv(SEALED/'ground_truth_images.csv'))
    orig_objs=[r for r in read_csv(SEALED/'ground_truth_objects.csv') if r['image_id'] in gts]
    assert orig_objs==read_csv(GT/'ground_truth_objects.csv')
    paths=reserved_images()
    assert set(orders)==set(gts)==set(splits)=={p.name for p in paths}
    assert len({r['scene_id'] for r in gts.values()})==len({r['scene_group_id'] for r in gts.values()})==len(paths)==90
    assert Counter(r['condition'] for r in gts.values())=={'normal':30,'crowded':30,'edge':30}
    public={r['scene_group_id'] for split in ('train','validation','stage2_test') for r in read_csv(DATA/f'public/{split}/ground_truth_images.csv')}
    references={r['derived_sha256'] for r in refs}|{r['source_sha256'] for r in refs}
    refpixels={inventory[r['source_sha256']]['pixel_sha256'] for r in refs}
    history={(r['image_id']):r for r in read_csv(OLD/'reserved_manifest_audited.csv')}
    prior_meta=load(OLD/'near_review.json')
    assert prior_meta['confirmed_leakage']==0 and prior_meta['audit_sha256']==sha(OLD/'data_audit.json')
    locked_paths=[ords,original_split,SEALED/'splits/stage3_test.txt',GT/'ground_truth_images.csv',GT/'ground_truth_objects.csv',
                  SEALED/'manifests/dataset_manifest.csv',SEALED/'audit/freeze_20261126.json',SEALED/'audit/image_inventory.json',
                  OLD/'near_review.json',OLD/'near_duplicates.csv',OLD/'data_audit.json',OLD/'reserved_manifest_audited.csv']
    hashes={key(p):sha(p) for p in locked_paths}
    rows, pictures, seen_bytes, seen_pixels=[],[],set(),set()
    for p in paths:
        name=p.name
        gt,m,split=gts[name],source[name],splits[name]
        assert gt==orig_gt[name] and gt['annotation_status']=='COMPLETE'
        assert not gt['scene_group_id'] in public
        assert (m['scene_id'],m['scene_group_id'])==(gt['scene_id'],gt['scene_group_id'])
        assert split['scene_group_id']==gt['scene_group_id']
        assert orders[name]['expected_counts']==REFERENCE
        original=ROOT/m['source_image']; annotation=ROOT/m['source_annotation']
        msha=sha(p); asha=sha(annotation); px=inventory[msha]['pixel_sha256']
        assert msha==sha(original)==frozen['images'][m['image_path']]==history[name]['sha256']
        assert asha==frozen['annotations'][m['source_annotation']]==history[name]['source_annotation_sha256']
        assert px==m['pixel_sha256'] and msha not in references|seen_bytes and px not in refpixels|seen_pixels
        seen_bytes.add(msha); seen_pixels.add(px)
        for path,digest in ((p,msha),(original,msha),(annotation,asha)):
            hashes[key(path)]=digest
        doc=load(annotation)
        w,h=int(gt['width']),int(gt['height'])
        assert (doc['imageWidth'],doc['imageHeight'])==(w,h) and Path(doc['imagePath']).name==original.name, name
        original_boxes=[]
        for shape in doc['shapes']:
            assert shape['shape_type']=='rectangle' and shape['label'] in classes,(name,shape['label'])
            original_boxes.append((classes[shape['label']],normalized_box(shape['points'])))
        actual=objects[name]
        assert len(actual)==len(original_boxes) and len({r['object_id'] for r in actual})==len(actual),name
        for r in actual:
            a,b,c,d=(float(r[k]) for k in native_boxes)
            assert r['ignore']=='0' and 0<=a<c<=w and 0<=b<d<=h,name
            index=next((i for i,(cl,box) in enumerate(original_boxes) if cl==r['class_id'] and
                        max(abs(x-y) for x,y in zip(box,(a,b,c,d),strict=True))<1e-7),None)
            assert index is not None,(name,r)
            original_boxes.pop(index)
        cc=Counter(r['class_id'] for r in actual)
        assert all(int(gt[label+'_count'])==cc[k] for k,label in class_map.items())
        truth='PASS' if not cc['0'] and all(cc[k]==REFERENCE[k] for k in '12345') else 'FAIL'
        assert truth==gt['ground_truth_label']==split['label']==m['label']==gt['reference_label_all_one'],name
        text=SEALED/'yolo/labels/test'/p.with_suffix('.txt').name
        yolo=[ln.split() for ln in text.read_text(encoding='utf-8-sig').splitlines() if ln.strip()]
        assert len(yolo)==len(actual)
        for r in actual:
            a,b,c,d=(float(r[k]) for k in native_boxes)
            norm=((a+c)/(2*w),(b+d)/(2*h),(c-a)/w,(d-b)/h)
            index=next((i for i,l in enumerate(yolo) if l[0]==r['class_id'] and
                        max(abs(float(x)-y) for x,y in zip(l[1:],norm,strict=True))<2e-5),None)
            assert index is not None,(name,r)
            yolo.pop(index)
        hashes[key(text)]=sha(text)
        rows.append(dict(image_id=name,scene_id=gt['scene_id'],scene_group_id=gt['scene_group_id'],condition=gt['condition'],
            image_path=key(p),source_image=m['source_image'],source_annotation=m['source_annotation'],
            annotation_sha256=asha,sha256=msha,pixel_sha256=px,phash=inventory[msha]['phash'],width=w,height=h,
            ground_truth=truth,non_catalogue_count=cc['0'],**{f'expected_ID{k}':REFERENCE[k] for k in '12345'}))
        frame=load_image_bgr(str(p))
        assert frame.shape[:2]==(h,w)
        view=cv2.resize(frame,(218,290),interpolation=cv2.INTER_AREA)
        for r in actual:
            a,b,c,d=[int(float(r[k])*(218/w if k.startswith('x') else 290/h)) for k in native_boxes]
            color=(40,68,239) if r['class_id']=='0' else (35,211,53)
            cv2.rectangle(view,(a,b),(c,d),color,1)
            cv2.putText(view,r['class_id'],(a,max(8,b-2)),cv2.FONT_HERSHEY_SIMPLEX,.32,color,1)
        view=cv2.copyMakeBorder(view,20,0,0,0,cv2.BORDER_CONSTANT,value=(35,35,35))
        cv2.putText(view,name,(5,14),cv2.FONT_HERSHEY_SIMPLEX,.40,(240,240,240),1)
        pictures.append(view)
    write_csv(HERE/'stage3_manifest.csv',rows)
    for name in ('ground_truth_images.csv','ground_truth_objects.csv'):
        copyfile(GT/name,HERE/name)
    sheets(HERE,pictures)
    save(HERE/'dataset_audit_receipt.json',dict(status='PENDING_VISUAL_CHECK',input_hashes=hashes,
        output_hashes={p:sha(HERE/p) for p in ('stage3_manifest.csv','ground_truth_images.csv','ground_truth_objects.csv')},
        frames=len(rows),active_objects=sum(map(len,objects.values())),class_support=dict(Counter(o['class_id'] for g in objects.values() for o in g)),
        exact_duplicates=0,public_scene_overlap=0,previous_near_pairs=prior_meta['pairs_reviewed']))


if __name__=='__main__':
    audit()

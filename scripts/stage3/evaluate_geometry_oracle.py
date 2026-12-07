"""Run controlled human-contour diagnostics on the explicit 15-image Val subset."""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.stage3 import oracle_contours as contour
from src.evaluator import evaluate, iou
from src.models.baseline1.features import load_image_bgr
from src.models.baseline3 import size_repaired as v2
from src.models.baseline3.inference import _observations
from src.p07_bridge import load_backend, validate_result

PACKAGE = ROOT/'outputs/geometry_oracle_annotation_package'
INTAKE = ROOT/'geometry_oracle_15JSON'
DATA = ROOT/'datasets/mechanical_components_v2'
VAL = DATA/'public/validation'
PAIRS = '01_待标注图片与JSON'
FIELDS = ('xmin','ymin','xmax','ymax')
MODES = ('measurement_washer','measurement_screw','measurement','foreground_shape','foreground','joint')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def box(row):
    return tuple(float(row[k]) for k in FIELDS)


def bind(fn, **bindings):
    result = FunctionType(fn.__code__,dict(fn.__globals__,**bindings),fn.__name__,fn.__defaults__,fn.__closure__)
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


class LocalForeground:
    """Replace only positive local foreground evidence after v2's global mask.

    Existing outside pixels and all downstream reducer rules remain intact.
    A new proxy is constructed per call and asserts the frozen call site.
    """
    def __init__(self, mask):
        self.mask = mask
        self.calls = 0
        self.added = 0

    def __getattr__(self, name):
        return getattr(cv2,name)

    def morphologyEx(self, image, op, kernel):
        result = cv2.morphologyEx(image,op,kernel)
        self.calls += 1
        assert self.calls <= 2 and op == (cv2.MORPH_OPEN if self.calls == 1 else cv2.MORPH_CLOSE)
        if self.calls == 2:
            assert result.shape==self.mask.shape
            self.added = int(np.count_nonzero(self.mask & (1-result)))
            result |= self.mask
        return result


def foreground_hook(native, frame, accepted, use_pixels):
    height,width = frame.shape[:2]
    mini = np.zeros((native.foreground.height,native.foreground.width),np.uint8)
    if use_pixels:
        full = np.zeros((height,width),np.uint8)
        for item in accepted.values():
            (x,y),mask,_ = item['mask']
            # Raster crop may have a one-pixel border outside the frame.
            l,t,r,b = max(0,x),max(0,y),min(width,x+mask.shape[1]),min(height,y+mask.shape[0])
            full[t:b,l:r] |= mask[t-y:b-y,l-x:r-x]
        mini = cv2.resize(full,mini.shape[::-1],interpolation=cv2.INTER_NEAREST)
    proxy = LocalForeground(mini)
    frozen = bind(v2.foreground_conservation,cv2=proxy)

    def foreground(provider, image, raw, supports):
        replaced = {**supports, **{i:[item['outer'].tolist()] for i,item in accepted.items()}}
        result = frozen(provider,image,raw,replaced)
        assert proxy.calls in (0,2)
        result['oracle_local_pixels_added'] = proxy.added
        result['oracle_background_guard_prevented_mask_stage'] = proxy.calls==0
        return result
    return foreground


def visualize(path, image_path, tasks):
    with Image.open(image_path) as source:
        im = source.convert('RGB')
    width,height = im.size
    im.thumbnail((850,1050))
    factor = np.array([im.width/width,im.height/height])
    overlay = ImageDraw.Draw(im)
    font = ImageFont.truetype(str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/arialbd.ttf'),20)
    for task in tasks:
        l,t,r,b = np.array(task['bbox'])*np.tile(factor,2)
        overlay.rectangle((l,t,r,b),outline='yellow',width=3)
        for label,shape in task['polygons'].items():
            kind, p = shape
            xy = [tuple(q) for q in p*factor]
            if xy:
                overlay.line(xy+([xy[0]] if kind=='polygon' else []),fill='cyan' if 'outer' in label else '#ff70ba',width=3)
        overlay.text((l,max(0,t-24)),f"{task['target_id']} | ID{task['class_id']} | {task['annotation_status']}",
                     font=font,fill='yellow',stroke_width=1,stroke_fill='black')
    im.save(path)


def validate_intake(out, reference, native):
    tasks = read_csv(PACKAGE/'03_标注任务清单.csv')
    manifest = {r['image_id']:r for r in read_csv(DATA/'manifests/validation.csv')}
    provenance = {r['image_id']:r for r in read_csv(DATA/'manifests/provenance.csv') if r['kind']=='validation'}
    objects = read_csv(VAL/'ground_truth_objects.csv')
    delivery = load(ROOT/'outputs/geometry_oracle_annotation_package_verification.json')
    delivery_files = {r['image_id']:r for r in delivery['files']}
    names = list(dict.fromkeys(t['image_id'] for t in tasks))
    assert len(names)==15 and set(names)<=set(manifest)
    expected_json = {Path(t['image_filename']).with_suffix('.json').name for t in tasks}
    assert expected_json=={p.name for p in INTAKE.glob('*.json')}
    originals = {}
    all_items, problems, inventory = {},[],[]
    mask_dir=out/'masks'
    mask_dir.mkdir()
    viz=out/'visualizations'
    viz.mkdir()
    shape_counts = dict(polygon=0,linestrip=0)
    for name in names:
        mt = manifest[name]
        assert mt['split']=='validation'
        evidence = delivery_files[name]
        path = ROOT/mt['image_path']
        original_label = ROOT/mt['annotation_path']
        assert path.parent==VAL/'images' and original_label.parent==VAL/'annotations'
        package_img=PACKAGE/PAIRS/name
        canonical=Path(name).with_suffix('.json').name
        package_label=PACKAGE/PAIRS/canonical
        returned=INTAKE/canonical
        for p in (path, original_label,package_img,package_label,returned):
            originals[str(p.relative_to(ROOT))]=sha(p)
        pr=provenance[name]
        raw=ROOT/pr['source']
        raw_ann=raw.with_suffix('.json')
        assert sha(raw)==sha(path)==pr['source_sha256']==pr['derived_sha256']
        assert sha(raw_ann)==sha(original_label)==pr['annotation_source_sha256']
        for p in (raw,raw_ann):
            originals[str(p.relative_to(ROOT))]=sha(p)
        assert sha(package_img)==evidence['copied_image_sha256']
        assert sha(package_label)==evidence['copied_json_sha256']
        with Image.open(path) as a, Image.open(package_img) as b:
            assert a.size==b.size and a.tobytes()==b.tobytes()
            size=a.size
        assert list(size)==native.calibration['frame_size']
        ann=load(returned)
        pre=load(package_label)
        assert {t['json_filename'] for t in tasks if t['image_id']==name}<={canonical,original_label.name}
        assert pre==dict(load(original_label),imagePath=name)
        assert ann['imagePath']==name and not ann.get('imageData')
        assert (ann['imageWidth'],ann['imageHeight'])==size
        rects=[r for r in ann['shapes'] if r['shape_type']=='rectangle']
        assert rects==pre['shapes'] and ann.get('flags')==pre.get('flags')
        group=[t for t in tasks if t['image_id']==name]
        lookup={t['target_id']:{} for t in group}
        for i,shape in enumerate(ann['shapes']):
            if shape['shape_type']=='rectangle':
                continue
            kind=shape['shape_type']
            shape_counts[kind]=shape_counts.get(kind,0)+1
            try:
                identifier,label,kind,coords=contour.associate(shape,group,rects,size)
                if label in lookup[identifier]:
                    prior_kind,prior_points=lookup[identifier][label]
                    if kind=='linestrip' and prior_kind=='linestrip':
                        # Preserve separate visible segments. Never fuse into a polygon.
                        lookup[identifier][label]=('linestrip',prior_points+[coords])
                    else:
                        lookup[identifier][label]=('duplicate',[])
                        raise ValueError(f'Duplicate contour {identifier}: {label}')
                else:
                    lookup[identifier][label]=(kind,[coords] if kind=='linestrip' else coords)
            except ValueError as exc:
                problems.append(dict(image_id=name,shape_index=i,problem=str(exc)))
        items = {}
        for task in group:
            ident=task['target_id']
            cid=int(task['class_id'])
            rect=rects[int(task['labelme_rectangle_number'])-1]
            assert rect['label']==task['original_label']
            rect_box=contour.rectangle(rect)
            gt,=[r for r in objects if r['image_id']==name and r['object_id']==task['labelme_rectangle_number'] and r['ignore']=='0']
            assert cid==int(gt['class_id']) and rect_box==box(gt)
            candidates=[o for o in reference[name]['objects'] if o['detector_class_id']==cid and iou(box(o),rect_box)>=.5]
            det=candidates[0] if len(candidates)==1 else None
            washer=ident.startswith('W')
            labels=('washer_outer','washer_inner') if washer else ('screw_outer','screw_shaft')
            item=dict(image_id=name,target_id=ident,bbox=rect_box,class_id=cid,polygons=lookup[ident],
                detector_id=det['detection_id'] if det else None,annotation_status='COMPLETE',
                labelme_rectangle_number=int(task['labelme_rectangle_number']),original_label=rect['label'])
            complete = all(lookup[ident].get(label, ('missing',None))[0]=='polygon' for label in labels)
            if not complete:
                item['annotation_status']='INCOMPLETE_OR_AMBIGUOUS'
            elif det is None or det['detection_id'] in items:
                item['annotation_status']='DETECTION_MATCH_AMBIGUOUS'
            else:
                try:
                    outer,inner=(lookup[ident][key][1] for key in labels)
                    family='5' if washer else '1'
                    measurement,mask=contour.measure(outer,inner,native.calibration['px_per_mm'],washer,
                        native.selection['selected'][family]['parameters'])
                    item.update(outer=outer,measurement=measurement,mask=mask,reference_det=det,
                        iou=iou(box(det),rect_box))
                    items[det['detection_id']]=item
                    origin,whole,region=mask
                    name_base=f'{Path(name).stem}-{ident}'
                    for suffix,pixels in [('foreground',whole),('aperture' if washer else 'shaft',region)]:
                        cv2.imencode('.png',pixels*255)[1].tofile(str(mask_dir/f'{name_base}-{suffix}.png'))
                    item['mask_origin_xy']=origin.tolist()
                except (ValueError,cv2.error) as exc:
                    item['annotation_status']='UNUSABLE_GEOMETRY'
                    problems.append(dict(image_id=name,target=ident,problem=str(exc)))
            inventory.append({k:item.get(k) for k in ('image_id','target_id','labelme_rectangle_number','original_label',
                'class_id','detector_id','iou','annotation_status','mask_origin_xy')} | dict(
                outer_type=lookup[ident].get(labels[0],('missing',))[0],second_type=lookup[ident].get(labels[1],('missing',))[0],
                input_image=mt['image_path'],original_labelme=mt['annotation_path'],returned_labelme=str(returned.relative_to(ROOT)),
                width=size[0],height=size[1],subtype=mt['non_catalogue_type'] if cid==0 else ''))
        all_items[name]=items
        if Path(name).stem in ('A048','A067','A164','A207','H018','H020','D14','D35'):
            display_items=[]
            for row in inventory:
                if row['image_id']!=name:
                    continue
                b=contour.rectangle(rects[row['labelme_rectangle_number']-1])
                display_items.append(dict(row,bbox=b,polygons={
                    k:v for k,v in lookup[row['target_id']].items() if v[0]=='polygon'}))
            visualize(viz/(Path(name).stem+'.png'),path,display_items)
    write_csv(out/'annotation_inventory.csv',inventory)
    return all_items, originals, inventory, problems, shape_counts


def judge_variant(mode,native,frame,raw,expected,original,matched):
    # Never replace evidence for existing detector or size-based ID0.
    eligible={i:t for i,t in matched.items() if t['reference_det']['class_id']!=0}
    use_measurement=mode in ('measurement','measurement_washer','measurement_screw','joint')
    use_foreground=mode in ('foreground_shape','foreground','joint')
    reliable={i:t for i,t in eligible.items() if t['measurement']['status']=='MEASURED_CANDIDATE'}
    replacements=copy.deepcopy(original)
    applied=[]
    if use_measurement:
        for i,t in reliable.items():
            if mode=='measurement_washer' and t['class_id']!=5 or mode=='measurement_screw' and t['class_id']==5:
                continue
            x1,y1,x2,y2=box(t['reference_det'])
            pad=max(24,round(max(x2-x1,y2-y1)*.35))
            origin=np.array([max(0,int(x1)-pad),max(0,int(y1)-pad)])
            m=copy.deepcopy(t['measurement'])
            for dim in m['dimensions'].values():
                dim['line_xy']=(np.asarray(dim['line_xy'])-origin).tolist()
            # Measurement alone must not replace foreground shape support.
            m['contours_xy']=replacements[i]['contours_xy']
            replacements[i]=m
            applied.append(i)
    bindings={}
    if use_foreground and eligible:
        bindings['foreground_conservation']=foreground_hook(native,frame,eligible,mode!='foreground_shape')
    process=bind(v2.RepairedSizeBackend.process_observations,**bindings)
    result=process(native,frame,raw,expected,measurement_cache=replacements)
    return validate_result(result,'baseline3',frame.shape),applied


def score_variant(out, mode, reference_run, subset, originals):
    pred=out/mode/'predictions'
    pred.mkdir(parents=True)
    images=read_csv(reference_run/'predictions/images.csv')
    objects=read_csv(reference_run/'predictions/objects.csv')
    counts=read_csv(reference_run/'predictions/counts.csv')
    for row in images:
        if row['image_id'] not in subset:continue
        result=subset[row['image_id']]
        for k in set(result)&set(row):row[k]=result[k]
    for row in objects:
        if row['image_id'] in subset:
            o=next(o for o in subset[row['image_id']]['objects'] if o['detection_id']==int(row['detection_id']))
            row['class_id']=o['class_id']
    for row in counts:
        if row['image_id'] in subset:
            row['observed_count']=subset[row['image_id']]['counts'][row['class_id']]
            row['difference']=row['observed_count']-int(row['expected_count'])
    for name, values in [('images',images),('objects',objects),('counts',counts)]:
        write_csv(pred/(name+'.csv'),values)
    save(pred/'oracle_diagnostics.json',subset)
    report=out/mode/'evaluation'
    evaluate(VAL/'ground_truth_images.csv', VAL/'ground_truth_objects.csv',
             DATA/'configs/expected_counts_validation.json', pred, report)
    details=report/'object_details.json'
    with (out/mode/'object_scoring.log').open('w',encoding='utf8') as log:
        subprocess.run([sys.executable,'-B',str(ROOT/'p08_object_observations.py'),'--dataset',str(VAL),
            '--predictions-dir',str(pred),'--output',str(report/'object_observations.json'),'--details-output',str(details)],
            cwd=ROOT,stdout=log,check=True)
    return load(report/'summary.json')['image_level_details']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',required=True,type=Path)
    args=parser.parse_args()
    ref_run=args.reference_run.resolve()
    approved=(ROOT/'outputs/stage3_geometry_oracle_reference').resolve()
    if not ref_run.is_relative_to(approved):
        parser.error('Reference must be from the dedicated Val80 run directory')
    command=load(ref_run/'command.json')
    assert Path(command['dataset']).resolve()==VAL.resolve()
    ref_pred=ref_run/'predictions'
    old=ROOT/'results/baseline3_v2_experiment/size_repair_v2/val_regression/baseline3-20261126-103248-747431/predictions'
    parity={n:read_csv(ref_pred/n)==read_csv(old/n) for n in ('images.csv','objects.csv','counts.csv')}
    assert all(parity.values()),parity
    root=ROOT/'results/stage3/geometry_oracle'
    out=root/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    registry=load(ROOT/'config/model_registry.json')
    frozen=registry['shared_files']|registry['models']['baseline3']['files']
    protected={name:sha(ROOT/name) for name in [*frozen,'src/p06_geometry.py','src/evaluator.py',
        'p08_object_observations.py','config/p07.json','config/model_registry.json','src/p07_bridge.py']}
    assert all(protected[k]==v for k,v in frozen.items())
    backend=load_backend('real','baseline3',load(ROOT/'config/p07.json'))
    native=backend.native
    reference={r['image_id']:r['result'] for r in load(ref_pred/'diagnostics.json')['images']}
    order={r['image_id']:r['expected_counts'] for r in load(DATA/'configs/expected_counts_validation.json')}
    truth={r['image_id']:r['ground_truth_label'] for r in read_csv(VAL/'ground_truth_images.csv')}
    matched,sources,inventory,issues,types=validate_intake(out,reference,native)
    save(out/'intake.json',dict(returned_json=15,paired_images=len(matched),contours=types,issues=issues,source_sha256=sources))
    all_modes={mode:{} for mode in MODES}
    image_rows=[]
    measure_rows=[]
    for name,items in matched.items():
        image=load_image_bgr(str(VAL/'images'/name))
        h,w=image.shape[:2]
        ref=reference[name]
        raw=_observations([[o[k] for k in (*FIELDS,'score')]+[o['detector_class_id']] for o in ref['objects']],w,h)
        assert [[o[k] for k in ('detection_id',*FIELDS,'score')] for o in raw['objects']]==[
            [o[k] for k in ('detection_id',*FIELDS,'score')] for o in ref['objects']]
        cached={}
        ids=iter(o['detection_id'] for o in raw['objects'] if o['class_id']!=0)
        def observe(*args,**kwargs):
            measurement=v2.measure_object(*args,**kwargs)
            cached[next(ids)]=copy.deepcopy(measurement)
            return measurement
        control=bind(v2.RepairedSizeBackend.process_observations,measure_object=observe)(native,image,raw,order[name])
        assert all(control[k]==ref[k] for k in ('status','objects','counts','inspection')),name
        image_row=dict(image_id=name,truth=truth[name],reference=ref['status'])
        for mode in MODES:
            result, applied=judge_variant(mode,native,image,raw,order[name],cached,items)
            assert not any(a['class_id']==0 and b['class_id']!=0 for a,b in zip(ref['objects'],result['objects'])),(name,mode)
            all_modes[mode][name]=result
            inspection=result['inspection']
            image_row.update({mode:result['status'],mode+'_reasons':'; '.join(
                inspection['decision_failure_reasons']+inspection['decision_review_reasons']),
                mode+'_measurement_ids':json.dumps(applied),
                mode+'_added_fg_pixels':inspection['foreground'].get('oracle_local_pixels_added',0)})
        image_rows.append(image_row)
        for i,item in items.items():
            old_evidence=item['reference_det'].get('size_evidence',{})
            human=item['measurement']
            new=next(o for o in all_modes['measurement'][name]['objects'] if o['detection_id']==i)['size_evidence']
            measure_rows.append(dict(image_id=name,target_id=item['target_id'],detection_id=i,
                class_id=item['class_id'],original_conclusion=old_evidence.get('conclusion'),
                original_reason=old_evidence.get('reason'),
                original_dimensions=json.dumps(old_evidence.get('measurement',{}).get('dimensions',{})),
                projected_manual_dimensions=json.dumps(human['dimensions']),
                manual_measurement_status=human['status'],measurement_quality=json.dumps(human['diagnostics']),
                oracle_conclusion=new.get('conclusion'),oracle_details=json.dumps(new.get('details',[])),
                frozen_bands=json.dumps(old_evidence.get('development_acceptance_bands',{})),
                oracle_intervals=json.dumps(new.get('dimension_evidence',{}))))
        print(name,*(image_row[k] for k in ('reference','measurement','foreground','joint')),flush=True)
    write_csv(out/'oracle_results.csv',image_rows)
    write_csv(out/'oracle_measurements.csv',measure_rows)
    summaries={m:score_variant(out,m,ref_run,subset,reference) for m,subset in all_modes.items()}
    baseline=load(ref_run/'evaluation/summary.json')['image_level_details']
    gains={m:[n for n,r in subset.items() if truth[n]=='PASS' and reference[n]['status']=='REVIEW' and r['status']=='PASS']
           for m,subset in all_modes.items()}
    assert all(sha(ROOT/k)==v for k,v in (protected | sources).items())
    save(out/'audit_summary.json',dict(scope='partial human-contour Oracle on 15 selected Val images, scored across original Val80',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        reference_run=str(ref_run),reference_parity=parity,reference=baseline,partial_oracles=summaries,
        recovered_true_pass=gains,matched_targets=sum(map(len,matched.values())),contours=types,intake_issues=issues,
        automatic_candidate='NOT_RUN',official_stage3='NOT_RUN',protected_sha256=protected,protected_sha256_after_match=True))
    print('Recovery:',gains,flush=True)


if __name__=='__main__':
    main()

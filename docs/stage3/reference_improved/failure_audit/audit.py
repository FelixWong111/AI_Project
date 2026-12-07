"""Attribute verdict errors from saved evidence. Does not import or run any model."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import cv2
import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[2]
ARCHIVE = RUN.parent / 'unet/reserved90_comparison/inference_trace.jsonl'
BOX = ('xmin', 'ymin', 'xmax', 'ymax')
CLASSES = '012345'
WO = dict.fromkeys(CLASSES, 1) | {'0': 0}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: compact(v) for k, v in row.items()})


def compact(v):
    return json.dumps(v, ensure_ascii=False, separators=(',', ':')) if isinstance(v,(dict,list)) else v


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def xy(row):
    return np.array([float(row[k]) for k in BOX])


def iou(a, b):
    cut = float(np.prod(np.maximum(0., np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
    return cut/(float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2]))-cut)


def align(raw, truth):
    """One-to-one, class blind. Preserve extra overlaps after assignment."""
    assert truth and raw
    grid = np.array([[iou(xy(t),xy(d)) for d in raw] for t in truth])
    eligible = grid >= .5
    selected = {i:j for i,j in zip(*linear_sum_assignment(-np.where(eligible,grid+len(truth)+1,0))) if eligible[i,j]}
    detections = []
    for j,d in enumerate(raw):
        candidates = sorted(np.flatnonzero(eligible[:,j]), key=lambda i: -grid[i,j])
        possible = [{'gt_id':truth[i]['object_id'],'gt_class':int(truth[i]['class_id']),'iou':float(grid[i,j])} for i in candidates]
        assigned = next((i for i,k in selected.items() if k==j),None)
        nearest = int(grid[:,j].argmax())
        detections.append(d | dict(assigned_gt_id=truth[assigned]['object_id'] if assigned is not None else None,
            assigned_gt_class=int(truth[assigned]['class_id']) if assigned is not None else None,
            assigned_iou=float(grid[assigned,j]) if assigned is not None else None,
            gt_at_iou50=possible, best_gt_id=truth[nearest]['object_id'],best_iou=float(grid[nearest,j]),
            duplicate_candidate=assigned is None and any(i in selected for i in candidates),
            peer_iou=[{'detection_id':x['detection_id'],'iou':val} for k,x in enumerate(raw)
                      if k!=j and (val:=iou(xy(d),xy(x)))>0]))
    misses = [{'gt_id':o['object_id'],'class_id':o['class_id'],'best_iou':float(grid[i].max())}
              for i,o in enumerate(truth) if i not in selected]
    return detections,misses


def counts(obj):
    values = Counter(str(o['class_id']) for o in obj)
    return {k:values[k] for k in CLASSES}


def mismatch(a, b):
    return any(a[k]!=b[k] for k in CLASSES)


def decode_rle(r):
    arr=np.zeros(int(np.prod(r['shape'])),np.uint8)
    for start,n in zip(*r['runs'],strict=True):
        arr[start:start+n]=1
    return arr.reshape(r['shape'])


def residual_regions(mask, truth, frame_size, minimum):
    _, labels, regions, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    scale=np.array(mask.shape[::-1])/frame_size
    output=[]
    for i,(x,y,w,h,area) in enumerate(regions[1:],1):
        if area<minimum:
            continue
        ypix,xpix=np.where(labels[y:y+h,x:x+w]==i)
        xpix=xpix+x; ypix=ypix+y
        inside=np.zeros(xpix.size,bool); overlaps=[]
        for box in truth:
            a,b,c,d=xy(box)*np.tile(scale,2)
            covered=(xpix+.5>=a)&(xpix+.5<c)&(ypix+.5>=b)&(ypix+.5<d)
            if covered.any():
                overlaps.append(dict(gt_id=box['object_id'],class_id=box['class_id'],pixels=int(covered.sum())))
            inside|=covered
        output.append(dict(x=int(x),y=int(y),width=int(w),height=int(h),area=int(area),
                           inside_gt_rectangles=int(inside.sum()),gt_rectangles=overlaps))
    return sorted(output,key=lambda r:-r['area'])


def decision(row, detections, misses, raw_counts):
    pred=row['outcomes']['A']
    dims=[o['size_evidence']['conclusion'] for o in pred['objects']]
    duplicates=[d for d in detections if d['duplicate_candidate']]
    confused=[d for d in detections if d['assigned_gt_class'] is not None and d['class_id']!=d['assigned_gt_class']]
    extra=[d for d in detections if d['assigned_gt_id'] is None and not d['duplicate_candidate']]
    if row['outcomes']['C']['final']=='PASS':
        return 'RECOVERED_H3_GEOMETRY'
    if pred['final']=='FAIL' and mismatch(raw_counts,WO):
        if duplicates:
            return 'DETECTOR_DUPLICATE'
        if misses:
            return 'DETECTOR_NO_MATCH'
        if confused:
            return 'DETECTOR_CLASS_CONFUSION'
        if extra:
            return 'DETECTOR_UNMATCHED_BOX'
    if pred['final']=='FAIL' and 'OUTSIDE_DEVELOPMENT_BAND' in dims:
        return 'SIZE_REASSIGNMENT_ID0'
    if pred['final']=='REVIEW':
        if 'UNMEASURABLE' in dims:
            return 'GEOMETRY_SUPPORT_FAILURE'
        if 'BORDERLINE_MEASUREMENT' in dims:
            return 'SIZE_BORDERLINE'
        if 'UNMATCHED_FOREGROUND' in pred['foreground_reason'] and not pred['foreground_clear']:
            return 'FOREGROUND_RESIDUAL_ONLY'
    return 'UNCONFIRMED'


def card(img, title, items, status='', lengths=False):
    height,width=img.shape[:2]
    canvas=cv2.resize(img,(460,612),interpolation=cv2.INTER_AREA)
    canvas=cv2.copyMakeBorder(canvas,32,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
    cv2.putText(canvas,f'{title}  {status}',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.54,(240,240,240),1,cv2.LINE_AA)
    scale=np.array([460/width,612/height])
    for d in items:
        cid=d['class_id']; label=str(d.get('detection_id',d.get('object_id')))
        a,b,c,e=(xy(d)*np.tile(scale,2)).astype(int); b+=32; e+=32
        color=(47,91,248) if str(cid)=='0' else (32,217,158)
        cv2.rectangle(canvas,(a,b),(c,e),color,1)
        label=f'{label}:ID{cid}' + (f" {d['score']:.2f}" if 'score' in d else '')
        if lengths and (ev:=d.get('size_evidence',{})):
            conclusion=ev['conclusion']
            if conclusion not in ('WITHIN_DEVELOPMENT_BAND','DETECTOR_NON_CATALOGUE'):
                label+= {'OUTSIDE_DEVELOPMENT_BAND':' OUT','UNMEASURABLE':' NO GEO',
                         'BORDERLINE_MEASUREMENT':' BORDER','AMBIGUOUS_INSTANCE_SUPPORT':' AMBIG',
                         'SPEC_REFERENCE_CONFLICT':' CONFLICT'}.get(conclusion,'')
        cv2.putText(canvas,label,(a,max(45,b)-2),cv2.FONT_HERSHEY_SIMPLEX,.39,(12,12,12),3)
        cv2.putText(canvas,label,(a,max(45,b)-2),cv2.FONT_HERSHEY_SIMPLEX,.39,color,1,cv2.LINE_AA)
    return canvas


def render(path, img, truth, gt_label, raw, ref, imp, mask_a, mask_c):
    def on_mask(mask):
        shown=img.copy()
        marked=cv2.resize(mask,img.shape[1::-1],interpolation=cv2.INTER_NEAREST)!=0
        shown[marked]=(shown[marked]*.20+np.array([60,40,245])*.80).astype(np.uint8)
        return shown
    top=(card(img,'Ground truth',truth,gt_label),card(img,'Shared YOLO',raw),card(on_mask(mask_a),'Reference residual',[],f'{mask_a.sum()} px'))
    bottom=(card(img,'Reference',ref['objects'],ref['final'],True),card(img,'Improved',imp['objects'],imp['final'],True),
            card(on_mask(mask_c),'Improved residual',[],f'{mask_c.sum()} px'))
    ok,encoded=cv2.imencode('.jpg',np.vstack((np.hstack(top),np.hstack(bottom))),[cv2.IMWRITE_JPEG_QUALITY,86])
    assert ok
    encoded.tofile(str(path))


def issue(o):
    ev=o['size_evidence']
    return dict(det=o['detection_id'],raw_id=o['detector_class_id'],final_id=o['class_id'],conclusion=ev['conclusion'],
                reason=ev.get('reason',''),dimensions=ev.get('details',[]))


CONCLUSIONS = {
    'DETECTOR_DUPLICATE':'同一已定位真值竞争多个保留框，原始计数或 ID0 已足以阻断。',
    'DETECTOR_CLASS_CONFUSION':'目标已定位，预测类目与真值不同，原始工单计数已不符。',
    'DETECTOR_NO_MATCH':'保存检测中存在未定位真值，需区分定位偏差和未保留检测。',
    'DETECTOR_UNMATCHED_BOX':'存在无匹配的额外框，原始工单不符。',
    'SIZE_REASSIGNMENT_ID0':'YOLO 计数正确，尺寸判断将目录件改为 ID0 并触发硬拒绝。',
    'GEOMETRY_SUPPORT_FAILURE':'已定位目标缺少可靠实测轮廓或尺寸，前景支持也随之受限。',
    'SIZE_BORDERLINE':'尺寸估计已取得，区间与冻结尺寸边界相交，尺寸本身足以阻断放行。',
    'FOREGROUND_RESIDUAL_ONLY':'计数和尺寸通过，唯一保留阻断是未匹配前景。',
    'RECOVERED_H3_GEOMETRY':'H3 替代失效垫片几何证据，复算前景后通过。',
    'UNCONFIRMED':'现有轨迹不足以确认主因。',
}


def main():
    paths=[RUN/n for n in ('stage3_inference_trace.jsonl','ground_truth_images.csv','ground_truth_objects.csv','per_image_results.csv',
                          'stage3_manifest.csv','stage3_metrics.csv','condition_comparison.csv','counting_metrics.csv',
                          'object_detection_metrics.csv','frozen_reference_manifest.json','frozen_improved_manifest.json',
                          'dataset_audit_receipt.json','stage3_final_report.md','candidate_selection.md','stage3_dataset_report.md',
                          'failure_analysis.md','reproduction.md','execution_receipt.json')]+[ARCHIVE]
    under_audit=load(RUN/'dataset_audit_receipt.json')['input_hashes']|load(RUN/'frozen_reference_manifest.json')['hashes']
    for path,h in under_audit.items(): assert sha(ROOT/path)==h,path
    initial={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    trace={r['image_id']:r for r in map(json.loads,paths[0].read_text(encoding='utf-8').splitlines())}
    old={r['image_id']:r for r in map(json.loads,ARCHIVE.read_text(encoding='utf-8').splitlines())}
    gt={r['image_id']:r for r in read(paths[1])}; roster={r['image_id']:r for r in read(RUN/'stage3_manifest.csv')}
    objs=defaultdict(list)
    for obj in read(paths[2]):
        assert obj['ignore']=='0'
        objs[obj['image_id']].append(obj)
    scored={(r['image_id'],r['scheme']):r for r in read(paths[3])}
    assert trace.keys()==gt.keys()==roster.keys()==old.keys() and len(trace)==90 and len(scored)==180
    raw_stats=Counter(); case_rows=[]; controls=[]
    (HERE/'overlays').mkdir(exist_ok=True); (HERE/'evidence').mkdir(exist_ok=True)
    for name,row in trace.items():
        condition=gt[name]['condition']; label=gt[name]['ground_truth_label']
        ref,imp=(row['outcomes'][k] for k in 'AC'); old_row=old[name]; raw=row['shared_yolo']
        assert raw==old_row['shared_yolo'] and row['events']==old_row['h3_events']
        for k,pred in zip('AC',(ref,imp),strict=True):
            assert pred['objects']==old_row['outcomes'][k]['objects'] and pred['final']==scored[name,k]['status']
            assert scored[name,k]['ground_truth']==label and json.loads(scored[name,k]['expected_counts'])=={k:1 for k in '12345'}
            raw_stats[condition,k,'correct']+=pred['final']==label
            raw_stats[condition,k,'review']+=pred['final']=='REVIEW'
            raw_stats[condition,k,'false_pass']+=pred['final']=='PASS' and label=='FAIL'
            raw_stats[condition,k,'false_fail']+=pred['final']=='FAIL' and label=='PASS'
        assert imp['objects']==ref['objects'] or (ref['final']=='REVIEW' and imp['final']=='PASS')
        if imp['final']==label and ref['final']==label:
            continue
        truth=objs[name]; detections,misses=align(raw,truth)
        actual=counts(truth); raw_count=counts(raw); v2_count=counts(ref['objects']); imp_count=counts(imp['objects'])
        assert v2_count==ref['observed_counts'] and imp_count==imp['observed_counts']
        assert label==('PASS' if not mismatch(actual,WO) else 'FAIL')
        primary=decision(row,detections,misses,raw_count)
        duplicates=[d for d in detections if d['duplicate_candidate']]
        confused=[d for d in detections if d['assigned_gt_class'] is not None and d['assigned_gt_class']!=d['class_id']]
        extra=[d for d in detections if d['assigned_gt_class'] is None]
        events=row['events']; take=sum(e.get('selection') in ('C5_ORIGINAL_BANDS','SCREW_MASK_SEEDED_V2_EXTERIOR') and
                                        not e.get('integration') for e in events)
        size=[issue(d) for d in ref['objects'] if d['size_evidence']['conclusion']!='WITHIN_DEVELOPMENT_BAND']
        secondary=[]
        if duplicates and primary!='DETECTOR_DUPLICATE': secondary.append('DUPLICATE_BOX')
        if confused and primary not in ('DETECTOR_CLASS_CONFUSION','DETECTOR_DUPLICATE'): secondary.append('CLASS_CONFUSION')
        if any(o['conclusion']=='OUTSIDE_DEVELOPMENT_BAND' for o in size) and primary!='SIZE_REASSIGNMENT_ID0': secondary.append('SIZE_REASSIGNMENT')
        if any(o['conclusion']=='UNMEASURABLE' for o in size) and primary!='GEOMETRY_SUPPORT_FAILURE': secondary.append('NO_TRUSTED_GEOMETRY')
        if any(o['conclusion']=='SPEC_REFERENCE_CONFLICT' for o in size): secondary.append('SPEC_REFERENCE_CONFLICT')
        fg='UNMATCHED_FOREGROUND' in ref['foreground_reason']
        if fg and primary!='FOREGROUND_RESIDUAL_ONLY': secondary.append('UNMATCHED_FOREGROUND')
        if 'OVERLAPPING_MEASURED_SHAPES' in ref['foreground_reason']: secondary.append('OVERLAPPING_MEASURED_SHAPES')
        if mismatch(v2_count,actual): secondary.append('FINAL_COUNT_MISMATCH')
        if events and not take: secondary.append('H3_REJECTED')
        mask_a=decode_rle(old_row['v2_residual']); mask_b=decode_rle(old_row['h3_residual'])
        assert int(mask_a.sum())==ref['residual_remaining'] and int(mask_b.sum())==imp['residual_remaining'] and imp['residual_excluded']==0
        frame_size=[int(gt[name][k]) for k in ('width','height')]
        regs_a=residual_regions(mask_a,truth,frame_size,30); regs_b=residual_regions(mask_b,truth,frame_size,30)
        path=ROOT/roster[name]['image_path']; raw_annotation=ROOT/roster[name]['source_annotation']
        assert sha(path)==roster[name]['sha256'] and sha(raw_annotation)==roster[name]['annotation_sha256']
        flags=dict(raw_detection_error=bool(misses or confused or extra),raw_work_order_count_mismatch=mismatch(raw_count,actual),
                   final_count_mismatch=mismatch(v2_count,actual),geometry_or_size_issue=any(o['conclusion']!='DETECTOR_NON_CATALOGUE' for o in size),
                   foreground_blocks_review=bool(ref['final']=='REVIEW' and not ref['foreground_clear']),
                   residual_blocks_review=bool(ref['final']=='REVIEW' and fg),foreground_sole_block=primary=='FOREGROUND_RESIDUAL_ONLY')
        record=dict(image_id=name,condition=condition,scene_id=gt[name]['scene_id'],ground_truth=label,reference=ref['final'],improved=imp['final'],
                    primary=primary,secondary=secondary,counts_gt=actual,counts_yolo=raw_count,counts_reference=v2_count,counts_improved=imp_count,
                    yolo_no_match=misses,yolo_duplicates=[d['detection_id'] for d in duplicates],
                    yolo_class_mismatches=[d['detection_id'] for d in confused],yolo_unmatched=[d['detection_id'] for d in extra],
                    minimum_assigned_iou=min(d['assigned_iou'] for d in detections if d['assigned_iou'] is not None),
                    overlapping_yolo_pairs=sum(len(d['peer_iou']) for d in detections)//2,
                    boxes_matching_multiple_gt=sum(len(d['gt_at_iou50'])>1 for d in detections),
                    v2_size_exceptions=size,h3_trigger=bool(events),h3_event_count=len(events),h3_takeovers=take,
                    h3_event_reasons=[f"d{e['detection_id']}: {e.get('business_gate') or e.get('selection')}" for e in events],
                    p1_eligible=row['eligible_semantic'],p1_excluded_px=imp['residual_excluded'],
                    ref_foreground_clear=ref['foreground_clear'],imp_foreground_clear=imp['foreground_clear'],
                    ref_foreground_reason=ref['foreground_reason'],imp_foreground_reason=imp['foreground_reason'],
                    ref_residual_px=int(mask_a.sum()),imp_residual_px=int(mask_b.sum()),ref_failures=ref['failures'],ref_reviews=ref['reasons'],
                    imp_failures=imp['failures'],imp_reviews=imp['reasons'],**flags,
                    conclusion=CONCLUSIONS[primary],original_image=roster[name]['image_path'],original_labelme=roster[name]['source_annotation'],
                    evidence=f'evidence/{path.stem}.json',overlay=f'overlays/{path.stem}.jpg')
        (controls if imp['final']==label else case_rows).append(record)
        save(HERE/record['evidence'],dict(summary=record,expected=WO,gt_objects=truth,raw_yolo_with_gt_alignment=detections,
             reference=ref,improved=imp,h3_events=events,residuals=dict(reference_rle=old_row['v2_residual'],
             improved_rle=old_row['h3_residual'],reference_components=regs_a,improved_components=regs_b)))
        frame=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        assert frame.shape[:2]==tuple(frame_size[::-1])
        render(HERE/record['overlay'],frame,truth,label,raw,ref,imp,mask_a,mask_b)
    totals=[]
    reasons=sorted({r['primary'] for r in case_rows})
    multilabel=('raw_detection_error','raw_work_order_count_mismatch','final_count_mismatch','geometry_or_size_issue',
                'foreground_blocks_review','residual_blocks_review','foreground_sole_block','h3_trigger')
    for scope in ('normal','crowded','edge','overall'):
        cond=lambda r: scope=='overall' or r['condition']==scope
        errors=[r for r in case_rows if cond(r)]
        selected=[g for g in gt.values() if cond(g)]
        scopes={r['condition'] for r in selected}
        for schem in 'AC':
            for k in ('correct','false_pass','false_fail','review'):
                v=sum(raw_stats[c,schem,k] for c in scopes)
                totals.append(dict(scope=scope,section='verdict',scheme=schem,metric=k,count=v,denominator=len(selected),fraction=v/len(selected)))
            for k in ('h3_trigger_images','h3_target_events','h3_takeover_images','p1_eligible_images','p1_excluded_pixels'):
                e=[r for r in errors+controls if cond(r)]
                value=dict(h3_trigger_images=sum(r['h3_trigger'] for r in e),h3_target_events=sum(r['h3_event_count'] for r in e),
                           h3_takeover_images=sum(r['h3_takeovers']>0 for r in e),p1_eligible_images=sum(r['p1_eligible']>0 for r in e),
                           p1_excluded_pixels=sum(r['p1_excluded_px'] for r in e))[k] if schem=='C' else 0
                images=k.endswith('_images')
                totals.append(dict(scope=scope,section='execution',scheme=schem,metric=k,count=value,
                                   denominator=len(selected) if images else '',fraction=value/len(selected) if images else ''))
        for scheme, group in [('C',errors),('A',errors+[{**r,'primary':'GEOMETRY_SUPPORT_FAILURE'} for r in controls if cond(r)])]:
            for k in reasons:
                v=sum(r['primary']==k for r in group)
                totals.append(dict(scope=scope,section='exclusive_primary',scheme=scheme,metric=k,count=v,
                                   denominator=len(group),fraction=v/len(group) if group else ''))
        for k in multilabel:
            v=sum(bool(r[k]) for r in errors)
            totals.append(dict(scope=scope,section='overlapping_flags',scheme='C',metric=k,count=v,denominator=len(errors),fraction=v/len(errors) if errors else ''))
    for f in ('stage3_metrics.csv','condition_comparison.csv'):
        for x in read(RUN/f):
            for field,keyname in [('correct','accuracy'),('review','review'),('false_fail','false_fail'),('false_pass','false_pass')]:
                row=next(r for r in totals if r['scope']==x['dataset'] and r['scheme']==x['scheme'] and r['metric']==field)
                assert abs((row['fraction'] if field=='correct' else row['count'])-float(x[keyname]))<1e-8
    assert len(case_rows)==25 and len(controls)==1 and Counter(r['condition'] for r in case_rows)=={'crowded':14,'edge':11}
    assert all(r['reference']==r['improved'] for r in case_rows)
    write(HERE/'per_image_root_causes.csv',case_rows)
    write(HERE/'recovery_control.csv',controls)
    write(HERE/'failure_statistics.csv',totals)
    for path,h in (initial|under_audit).items(): assert sha(ROOT/path)==h,path
    save(HERE/'audit_manifest.json',dict(verified_inputs=initial, verified_frozen_source_bundle=under_audit,
         audit_script_sha256=sha(Path(__file__)),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         runtime=dict(python=sys.version.split()[0],os=platform.platform(),numpy=np.__version__,opencv=cv2.__version__,scipy=scipy_version),
         threshold_iou=.5,foreground_area_px=30,audit_window='90 saved predictions plus 25 failures and one recovered control',
         archived_residual_parity='Bits from historical inference. Checked raw detector, objects and H3 events across all 90. Verified mask pixel totals for displayed 26.',
         no_inference_or_fitting=True,outputs={p.relative_to(HERE).as_posix():sha(p) for p in
           [HERE/'per_image_root_causes.csv',HERE/'recovery_control.csv',HERE/'failure_statistics.csv',
            *sorted((HERE/'overlays').glob('*.jpg')),*sorted((HERE/'evidence').glob('*.json'))]}))
    print(dict(errors=dict(Counter(r['primary'] for r in case_rows)),h3_cases=sum(r['h3_trigger'] for r in case_rows)),flush=True)


if __name__=='__main__':
    main()

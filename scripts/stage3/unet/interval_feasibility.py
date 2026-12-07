"""Read-only model experiment on the explicitly listed size-special partitions."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha
from scripts.stage3.unet.evaluate_system_ablation import SETTINGS, protect
from src.evaluator import iou
from src.improvements.unet_system_ablation import BOX, SystemAblation, Timing, analyze_masks
from src.models.baseline1.features import load_image_bgr
from src.models.baseline3.size_repaired import assess, measure_object
from src.p07_bridge import load_backend
from src.work_orders import reference_counts

DATA = ROOT/'datasets/mechanical_components_v2/size_special'
OUT = ROOT/'outputs/stage3/unet/interval_feasibility'
HISTORY = ROOT/'results/baseline3_v2_experiment/size_repair_v2'
SPLITS = {'development': 'development', 'retained_scene_validation': 'regression_used'}
CHALLENGES = {'DIM-SPECIMEN-03': [1, 2, 3], 'DIM-SPECIMEN-05': [5], 'DIM-SPECIMEN-08': [4]}


def archive():
    record = load(HISTORY/'measurement_archive.json')
    payload = gzip.decompress((ROOT/record['path']).read_bytes())
    if hashlib.sha256(payload).hexdigest() != record['uncompressed_sha256']:
        raise ValueError('Historical v2 cache SHA mismatch')
    entries = {r['uid']: r['measurement'] for r in json.loads(payload) if r['uid'].startswith('dimension_')}
    return {r['image_id']: (r, entries[r['uid']]) for r in load(HISTORY/'development_jobs.json')
            if r['uid'] in entries}


def target_box(row, detections):
    """Use the unique supported target. Historical foreground ROIs are diagnostic only."""
    if row['target_box'] and row['crop_xyxy']:
        left, top, _, _ = json.loads(row['crop_xyxy'])
        local = json.loads(row['target_box'])
        historical = np.asarray(local)+[left, top, left, top]
        candidates = [o for o in detections if iou([o[k] for k in BOX], historical) >= .5]
        if len(candidates) == 1:
            return [candidates[0][k] for k in BOX], 'FROZEN_YOLO', candidates[0]['class_id']
        if not candidates and not detections and row['roi_method'] == 'foreground_measurement_roi_no_gt':
            return historical.tolist(), 'HISTORICAL_FOREGROUND_DIAGNOSTIC', None
    return None, 'MISSING_OR_AMBIGUOUS_TARGET', None


def traditional(frame, box, cid, native, cached, detected):
    x,y,r,b = box
    h,w = frame.shape[:2]
    pad = max(24,round(max(r-x,b-y)*.35))
    l,t,xh,yh = max(0,int(x)-pad),max(0,int(y)-pad),min(w,int(np.ceil(r))+pad),min(h,int(np.ceil(b))+pad)
    local = [x-l,y-t,r-l,b-t]
    peers=[]
    for obj in detected:
        a,c,d,e=[obj[k] for k in BOX]
        if [a,c,d,e]!=box and min(xh,d)>max(l,a) and min(yh,e)>max(t,c):
            peers.append([a-l,c-t,d-l,e-t])
    if cached:
        job, measurement = cached
        if (job['class_id'] == cid and job['crop_xyxy'] == [l,t,xh,yh] and
                job['excluded_boxes']==peers and np.allclose(job['target_box'], local, atol=1e-5,rtol=0)):
            return measurement, 'VERIFIED_V2_ARCHIVE'
    family = '1' if cid in (1,2,3) else str(cid)
    params = {k:v for k,v in native.selection['selected'][family]['parameters'].items() if k!='targeted'}
    return measure_object(frame[t:yh,l:xh], cid, native.calibration['px_per_mm'], params,
                          target_box=local, excluded_boxes=peers), 'FRESH_V2'


def unavailable(reason):
    return dict(status='UNMEASURABLE', reason=reason, dimensions={},
                diagnostics=dict(quality_valid_for_rejection=False))


def measure_row(row, study, cached):
    path = (ROOT/row['image_path']).resolve()
    if path.parent != (DATA/SPLITS[row['experiment_split']]).resolve() or sha(path)!=row['derived_sha256']:
        raise ValueError(f'Unexpected size-special image: {path}')
    frame = load_image_bgr(str(path))
    if list(frame.shape[:2][::-1]) != study.native.calibration['frame_size']:
        raise ValueError('Unexpected dimensional image size')
    detected = study.native.detector.infer(frame, reference_counts())['objects']
    box, route, raw_cls = target_box(row, detected)
    true_id = int(row['official_class_id'])
    tests = [true_id] if true_id else CHALLENGES[row['physical_sample_id']]
    cid = tests[0]
    if box is None:
        legacy, source = unavailable(route), 'NO_TARGET'
        direct = unavailable(route)
    else:
        legacy, source = traditional(frame, box, cid, study.native, cached, detected)
        if cid == 4:
            direct = dict(unavailable('UNET_NUT_OUT_OF_SCOPE'), status='NOT_APPLICABLE')
        else:
            obj = dict(zip(BOX,box), class_id=cid, detection_id=0)
            masks, = study.predict_masks(frame,[obj],Timing())
            family = '5' if cid==5 else '1'
            evidence = analyze_masks(*masks,obj,study.native.calibration['px_per_mm'],
                study.settings,study.native.selection['selected'][family]['parameters'],True)
            direct = evidence.measurement or unavailable(evidence.size_reason)
    bands = study.native.selection['bands']
    specs = {s['class_id']:s for s in study.native.specifications}
    methods = {}
    for method,m in [('v2',legacy),('unet',direct)]:
        required = bands[str(cid)]
        record = dict(status=m['status'], reason=m['reason'], quality=m['diagnostics'],
                      dimensions={k:v for k,v in m['dimensions'].items() if k in required})
        record['challenged'] = {str(k):assess(m,k,bands,specs[k]) for k in tests} if m['status']!='NOT_APPLICABLE' else {}
        methods[method] = record
    return dict(image_id=row['image_id'], image_path=row['image_path'], scene_id=row['scene_id'],
                specimen=row['physical_sample_id'], truth_id=true_id, nominal=row['nominal_specification'],
                family=cid, split=row['experiment_split'], raw_class_id=raw_cls, raw_objects=detected, box=box,
                legacy_source=source, roi_route=route, methods=methods)


def inventory(rows):
    assert Counter(r['experiment_split'] for r in rows)=={'development':154,'retained_scene_validation':66}
    assert len({r['scene_id'] for r in rows})==len({r['derived_sha256'] for r in rows})==220
    groups=defaultdict(list)
    for r in rows:
        groups[r['physical_sample_id']].append(r)
    result={}
    for specimen, items in sorted(groups.items()):
        assert len({(r['official_class_id'],r['nominal_specification']) for r in items})==1
        result[specimen]=dict(nominal=items[0]['nominal_specification'], id=int(items[0]['official_class_id']),
            scenes=dict(Counter(r['experiment_split'] for r in items)),
            labelled_caliper_views=sum(bool(r['actual_caliper_measurements_mm']) for r in items))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=tuple(SPLITS), required=True)
    p.add_argument('--run-dir', type=Path)
    args=p.parse_args()
    manifest=DATA/'manifest.csv'
    rows=read_csv(manifest)
    groups=inventory(rows)
    if args.split == 'development':
        out=OUT/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        out.mkdir(parents=True)
    else:
        if not args.run_dir:
            p.error('Regression requires a completed development run')
        out=args.run_dir.resolve()
        if out.parent!=OUT or not (out/'development.json').is_file() or not (out/'fit_decision.json').is_file():
            p.error('Use the completed run with frozen feasibility decision')
    destination=out/(args.split+'.json')
    if destination.exists():
        raise FileExistsError(destination)
    print(out,flush=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    settings=load(SETTINGS)
    checkpoint=ROOT/settings['checkpoint']
    assert sha(checkpoint)==settings['checkpoint_sha256']
    before=protect(checkpoint)
    native=load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    study=SystemAblation(native,checkpoint,settings)
    cache=archive() if args.split=='development' else {}
    records=[]
    for row in rows:
        if row['experiment_split']!=args.split:
            continue
        records.append(measure_row(row,study,cache.get(row['image_id'])))
        if len(records)%20==0:
            print(args.split,len(records),flush=True)
    assert before==protect(checkpoint)
    save(destination,records)
    if args.split=='development':
        save(out/'inventory.json',dict(specimens=groups,manifest_sha256=sha(manifest),protected_sha256=before,
            script_sha256=sha(Path(__file__)), stage3_reserved='NOT_ACCESSED',
            calibration=native.calibration['px_per_mm']))
    print('Saved',len(records),dict(Counter(r['legacy_source'] for r in records)),flush=True)


if __name__=='__main__':
    main()

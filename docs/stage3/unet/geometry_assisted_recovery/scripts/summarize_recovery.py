"""Report new geometry on cached Polygon pairs and summarize A/B/C replay."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from develop_geometry import GEO, HERE, PAIRS, ROOT, SETTINGS, load, read_csv, save, sha, write_csv
from recovery import dimension_keys, geometry_evidence, supports_band
from src.improvements.unet_system_ablation import BOX
from src.models.baseline1.features import load_image_bgr
from src.stage3.unet.dataset import Roi


def paired_geometry(base,frozen):
    supplied=load(SETTINGS)
    geometry_path=ROOT/'models/release/baseline3'
    native=SimpleNamespace(calibration=load(geometry_path/'calibration.json'),
        selection=load(geometry_path/'selection.json'))
    native.specifications=load(ROOT/native.selection['nominal_specs_path'])['items']
    source={r['image_id']:r for r in load(PAIRS)}
    archive=load(GEO)
    network={'side':192,'padding':.18}
    paired,attempts=[],[]
    with np.load(GEO.parent/'frozen_masks.npz',allow_pickle=False) as cache:
        for row in archive:
            image=row['image']
            record=source[image]
            path=(ROOT/row['path']).resolve()
            assert path.parent==(ROOT/'datasets/mechanical_components_v2/size_special/development').resolve()
            assert sha(path)==row['sha']
            cid=record['family']
            selected=None
            guard='NO_ROI_OR_MASK'
            if row['mask_sha256'] and record['box']:
                name=Path(image).stem
                mask=cache[name+'_packbits']
                assert hashlib.sha256(mask.tobytes()).hexdigest()==row['mask_sha256']
                shape=tuple(cache[name+'_shape'])
                exterior,child=np.unpackbits(mask,count=int(np.prod(shape))).reshape(shape)
                frame=load_image_bgr(str(path))
                obj=dict(zip(BOX,record['box'],strict=True),class_id=cid,detection_id=-1)
                roi=Roi.from_box(record['box'],frame.shape[1::-1],network['side'],network['padding'])
                # All these specialty images have a single physically placed target.
                selected=geometry_evidence(native,frame,(roi,exterior,child),obj,[obj],supplied,network,frozen)
                guard=supports_band(native,selected,cid)
            attempts.append(dict(image_id=image,scene=row['scene'],specimen=row['specimen'],true_class=row['cid'],
                queried_catalogue_class=cid,ROI=row['roi_route'],
                accepted_geometry=bool(selected and not selected.reason),decision_support=not guard,
                reason=guard or 'SUPPORTS_FROZEN_BAND'))
            for dim in dimension_keys(cid):
                reference=row['polygon'].get(dim)
                baseline=record['methods']['v2']['dimensions'].get(dim,{}).get('mm_estimate')
                generated=selected.business['dimensions'][dim]['mm_estimate'] if selected and selected.business else None
                paired.append(dict(image_id=image,scene=row['scene'],class_id=row['cid'],dimension=dim,
                    manual_projected_mm=reference,v2_projected_mm=baseline,new_projected_mm=generated,
                    v2_error=None if baseline is None or reference is None else baseline-reference,
                    new_error=None if generated is None or reference is None else generated-reference,
                    ROI=row['roi_route'],quality=guard or 'PASS'))
    write_csv(base/'development_new_geometry.csv',paired)
    write_csv(base/'development_geometry_quality.csv',attempts)
    return paired,attempts


def summarize(run_id):
    base=HERE/'results'/run_id
    out=base/'val80'
    frozen=load(base/'freeze.json')
    assert sha(base/'freeze.json')==load(out/'receipt.json')['freeze_sha256']
    paired,attempts=paired_geometry(base,frozen)
    mask=read_csv(base/'development_mask_metrics.csv')
    mask_stats=[]
    for channel in ('W1','W2','S1','S2'):
        rows=[r for r in mask if r['channel']==channel]
        averages={k:float(np.mean([float(r[k]) for r in rows])) for k in ('iou','dice','boundary_f1')}
        mask_stats.append(dict(channel=channel,n=len(rows),**averages))
    write_csv(base/'mask_summary.csv',mask_stats)
    metrics=[]
    for dim in ('outer_diameter','inner_diameter','underhead_length','thread_major_diameter'):
        legal=[r for r in paired if r['dimension']==dim and r['class_id']!='0' and r['ROI']=='FROZEN_YOLO']
        common=[r for r in legal if r['v2_error'] is not None and r['new_error'] is not None]
        metrics.append(dict(dimension=dim,n=len(legal),new_numeric=sum(r['new_error'] is not None for r in legal),
            v2_numeric=sum(r['v2_error'] is not None for r in legal),common_measured=len(common),
            new_paired_MAE_mm=float(np.mean([abs(r['new_error']) for r in common])) if common else None,
            v2_paired_MAE_mm=float(np.mean([abs(r['v2_error']) for r in common])) if common else None))
    write_csv(base/'geometry_summary.csv',metrics)
    rows=read_csv(out/'per_image_results.csv')
    snapshots=load(out/'evidence_trace.json')
    evidence={(r['image_id'],r['variant']):r for r in snapshots}
    residual={(r['image_id'],r['variant']):r for r in read_csv(out/'foreground_residuals.csv')}
    required={r['image_id'] for r in read_csv(out/'nine_image_sources.csv')}
    diagnostics=[]
    for r in rows:
        if r['image_id'] not in required:
            continue
        key=r['image_id'],r['variant']
        item=evidence[key]
        diagnostics.append(dict(image_id=r['image_id'],variant=r['variant'],truth=r['truth'],final=r['final'],
            evidence_choices=' | '.join(f"{a['detection_id']}:{a['selection']}:{a.get('business_gate','')}" for a in item['events']),
            foreground_pixels=residual[key]['observation_pixels'],residual_pixels=residual[key]['residual_pixels'],
            review_reasons=' | '.join(item['decision_review_reasons'])))
    write_csv(out/'nine_case_comparison.csv',diagnostics)
    overlays=[]
    for name in sorted(required):
        directory=base/'overlays'/Path(name).stem
        for path in sorted(directory.iterdir()):
            overlays.append(dict(image_id=name,path=path.relative_to(base).as_posix(),sha256=sha(path)))
    write_csv(out/'overlay_manifest.csv',overlays)
    time=[]
    for mode in ('A','B','C'):
        selected=[r for r in rows if r['variant']==mode]
        attempted=[r for r in selected if int(r['attempts'])>0]
        for column in ('processing_ms','yolo_ms','legacy_measure_ms','original_foreground_ms',
                       'unet_forward_ms','roi_crop_ms','mask_postprocess_ms','unet_geometry_ms',
                       'foreground_rerun_ms','auxiliary_ms'):
            scope=attempted if column.startswith(('unet_','roi_','mask_','foreground_rerun','auxiliary')) else selected
            samples=[float(r[column]) for r in scope if float(r[column])>0]
            time.append(dict(variant=mode,phase=column,n=len(samples),
                             median_ms=float(np.median(samples)) if samples else None,
                             p95_ms=float(np.percentile(samples,95)) if samples else None))
    write_csv(out/'latency_summary.csv',time)
    gate=Counter((r['variant'],str(e.get('class_id')),e.get('shape_gate','ERROR'),e['selection'])
                 for r in snapshots for e in r['events'])
    write_csv(out/'geometry_gate_summary.csv',[dict(variant=m,class_id=c,quality=q,outcome=d,n=n)
                                               for (m,c,q,d),n in gate.items()])
    save(base/'summary_receipt.json',dict(annotated_development_targets=len(attempts),
        development_false_accept_in_queried_dimension_gate=sum(r['true_class']=='0' and r['decision_support'] for r in attempts),
        development_wrong_targets=sum(r['true_class']=='0' for r in attempts),
        annotated_development_mask_metrics=len(mask),nine_case_rows=len(diagnostics),png_or_jpeg_artifacts=len(overlays),
        shape_thresholds_changed_after_freeze=False,
        notes='The A/B/C replay does not train or replace any production model. Polygon errors are projected dimensions.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    summarize(parser.parse_args().run_id)

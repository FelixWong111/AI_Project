"""Summarize a fresh P08 Val80 run and archived development experiments."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run
    out = Path('docs/stage3/review_diagnosis')
    viz = out / 'visualizations'
    viz.mkdir(parents=True, exist_ok=True)
    data = Path('datasets/mechanical_components_v2/public/validation')
    gt = {r['image_id']: r for r in read_csv(data/'ground_truth_images.csv')}
    gt_objects = read_csv(data/'ground_truth_objects.csv')
    diag = read_json(run/'predictions/diagnostics.json')['images']
    archive = Path('results/baseline3_v2_experiment')
    yolo = archive/'validation/new_c0.35_n0.5/baseline3-20261126-042936-521860'
    pre = {r['image_id']: r['status'] for r in read_csv(yolo/'predictions/images.csv')}
    assert len(gt) == len(diag) == len(pre) == 80 and {r['image_id'] for r in diag} == set(gt) == set(pre)
    cases, objects = [], []
    matrix = Counter()
    for record in diag:
        name = record['image_id']
        result = record['result']
        status = result['status']
        label = gt[name]['ground_truth_label']
        matrix[label, status] += 1
        inspection = result.get('inspection', {})
        triggers = inspection.get('decision_review_reasons', [])
        reasons = []
        for obj in result.get('objects', []):
            evidence = obj.get('size_evidence', {})
            conclusion = evidence.get('conclusion', '')
            measurement = evidence.get('measurement', {})
            if conclusion in ('UNMEASURABLE','BORDERLINE_MEASUREMENT','SPEC_REFERENCE_CONFLICT','AMBIGUOUS_INSTANCE_SUPPORT'):
                reason = measurement.get('reason') or conclusion
                reasons.append((obj['detection_id'], obj['detector_class_id'], reason))
            objects.append(dict(image_id=name, scene_id=gt[name]['scene_id'], truth=label,
                status=status, detection_id=obj['detection_id'], raw_class=obj.get('detector_class_id'),
                final_class=obj['class_id'], score=obj['score'],
                box=json.dumps([obj[k] for k in ('xmin','ymin','xmax','ymax')]),
                conclusion=conclusion, reason=evidence.get('reason',''), dimensions=json.dumps(measurement.get('dimensions',{})),
                evidence=json.dumps(evidence,ensure_ascii=False), calibration=json.dumps(inspection.get('calibration',{})),
                specifications=json.dumps(inspection.get('specifications',[]))))
        if status == label:
            continue
        # One category per scene. Prefer the upstream failed measurement over
        # downstream missing shape support or simultaneous threshold warnings.
        codes = [r[2] for r in reasons]
        if any('SHAFT_EXTERIOR' in c for c in codes):
            cause = 'shaft exterior support'
        elif any(c in ('ELLIPSE_SUPPORT_DEGENERATE','INNER_HOLE_NOT_UNAMBIGUOUS') for c in codes):
            cause = 'washer contour/aperture support'
        elif 'BORDERLINE_MEASUREMENT' in codes:
            cause = 'borderline geometry evidence'
        elif 'SPEC_REFERENCE_CONFLICT' in codes:
            cause = 'specification evidence conflict'
        elif any('UNMATCHED_FOREGROUND' in c for c in triggers):
            cause = 'foreground residual, source unconfirmed'
        else:
            cause = 'other decision or insufficient evidence'
        cases.append(dict(image_id=name,scene_id=gt[name]['scene_id'],truth=label,prediction=status,
            yolo_count_status=pre[name],expected=json.dumps(result.get('expected_counts')),
            observed=json.dumps(result.get('counts')),primary_cause=cause,contributing_causes=json.dumps(reasons),
            review_trigger='; '.join(triggers),failure_trigger='; '.join(inspection.get('decision_failure_reasons',[])),
            evidence=str(run/'predictions/diagnostics.json'),confidence='high for code trigger; physical origin unverified'))
    write_csv(out/'review_cases.csv',cases)
    write_csv(out/'object_diagnostics.csv',objects)
    reviews = [r for r in cases if r['prediction']=='REVIEW']
    cause_rows = []
    for cause, n in Counter(r['primary_cause'] for r in reviews).most_common():
        subset = [r for r in reviews if r['primary_cause']==cause]
        cause_rows.append(dict(cause=cause, pass_review=sum(r['truth']=='PASS' for r in subset),
            fail_review=sum(r['truth']=='FAIL' for r in subset), flagged_targets=sum(len(json.loads(r['contributing_causes'])) for r in subset),
            proportion=n/len(reviews), images=' '.join(r['image_id'] for r in subset)))
    write_csv(out/'cause_statistics.csv',cause_rows)
    parts = []
    for cid in range(6):
        eligible = [r for r in objects if r['raw_class']==cid]
        flagged = [r for r in eligible if r['status']=='REVIEW' and r['conclusion'] in
            ('UNMEASURABLE','BORDERLINE_MEASUREMENT','SPEC_REFERENCE_CONFLICT','AMBIGUOUS_INSTANCE_SUPPORT')]
        parts.append(dict(class_id=cid, gt_instances=sum(int(r['class_id'])==cid and r['ignore']=='0' for r in gt_objects),
            detector_instances=len(eligible), flagged_targets=len(flagged), share=len(flagged)/len(eligible) if eligible else None,
            reasons=dict(Counter(r['reason'] or r['conclusion'] for r in flagged))))
    write_csv(out/'class_review_statistics.csv',parts)
    ablations = []
    for mode, source in [('A frozen fresh',run),('B count-only archived',yolo)]:
        m = read_json(source/'evaluation/summary.json')['image_level_details']
        cm = m['confusion_matrix']
        ablations.append(dict(mode=mode,accuracy=m['all_input_correct_fraction'],coverage=m['eligible_coverage'],
            pass_release=cm['tn']/40,pass_review=sum(r['truth']=='PASS' for r in reviews) if source==run else 0,
            false_pass=cm['fn'],false_fail=cm['fp'],id0_recall=read_json(source/'evaluation/object_observations.json')['classes']['0']['recall']))
    for row in read_csv(archive/'size_caliper_v3/comparison.csv'):
        if row['stage']=='Reused Val' and row['method'] in ('B','C'):
            ablations.append(dict(mode='C archived caliper '+row['method'],accuracy=row['accuracy'],coverage=row['coverage'],
                pass_release=row['normal_pass_rate'],pass_review=40-int(row['pass_count'])-int(row['false_fail']),
                false_pass=row['false_pass'],false_fail=row['false_fail'],id0_recall=float(row['id0_tp'])/(int(row['id0_tp'])+int(row['id0_fn']))))
    ablations.append(dict.fromkeys(ablations[0],'NOT_RUN') | {'mode':'D Oracle'})
    write_csv(out/'ablation_results.csv',ablations)
    # Render observed geometry only; the frozen exporter omits masks/contours.
    samples=['A005.jpg','A088.jpg','H018.jpg','H039.jpg','H059.jpg']
    id0_case=next((r['image_id'] for r in objects if r['final_class']==0 and r['raw_class']!=0 and
        any(g['image_id']==r['image_id'] and g['class_id']=='0' for g in gt_objects)),None)
    if id0_case:samples.append(id0_case)
    for name in samples:
        with Image.open(data/'images'/name) as src:
            scale=950/src.height
            resized=src.convert('RGB').resize((round(src.width*scale),950))
        canvas=Image.new('RGB',(resized.width,1030),'#101820');canvas.paste(resized)
        draw=ImageDraw.Draw(canvas)
        for g in gt_objects:
            if g['image_id']==name and g['ignore']=='0':
                box=[float(g[k])*scale for k in ('xmin','ymin','xmax','ymax')]
                draw.rectangle(box,outline='lime',width=2);draw.text((box[0],box[3]),'GT '+g['class_id'],fill='lime')
        for r in objects:
            if r['image_id']!=name:continue
            box=[x*scale for x in json.loads(r['box'])]
            draw.rectangle(box,outline='cyan',width=2)
            draw.text(box[:2],f"{r['detection_id']}: {r['raw_class']}->{r['final_class']} {r['score']:.2f}",fill='cyan',stroke_width=1)
            for dim in json.loads(r['dimensions']).values():
                line=dim.get('line_xy_original')
                if line:draw.line([tuple(x*scale for x in pt) for pt in line],fill='orange',width=2)
        item=next((r for r in cases if r['image_id']==name),None)
        draw.text((8,960),name+' | green GT, cyan YOLO, orange v2 measurement',fill='white')
        draw.text((8,980),f"{item['prediction']} | {item['primary_cause']}" if item else 'Inspect object_diagnostics.csv for object evidence',fill='white')
        draw.text((8,1000),'Masks unavailable in frozen export. Millimetres are provisional.',fill='white')
        canvas.save(viz/(Path(name).stem+'.png'))
    summary=dict(run=str(run),matrix={f'{a}/{b}':n for (a,b),n in matrix.items()},causes=cause_rows,
        categories=parts,experiments=ablations,oracle='NOT_RUN: no verified per-object physical sizes/endpoints',
        archived_yolo_correct_pass_to_review=sum(r['truth']=='PASS' and r['prediction']=='REVIEW' and r['yolo_count_status']=='PASS' for r in cases),
        archived_yolo_false_pass_corrected=sum(pre[name]=='PASS' and gt[name]['ground_truth_label']=='FAIL'
            and record['result']['status']=='FAIL' for record in diag for name in [record['image_id']]),
        visuals=samples)
    (out/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()

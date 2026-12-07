"""Compare saved Stage 3 washer predictions and draw public-Val ROI evidence."""
import argparse
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.stage3.evaluate_washer_verification import read, rows, save

FOCUS = ('A067','A088','A091','A136','A164','A165','A207','A208')
MODES = ('reference','candidate','least-squares')


def observations(run, mode):
    records = read(run/mode/'predictions/diagnostics.json')['images']
    return {item['image_id']: item['result'] for item in records}


def diagnostic(obj):
    return obj.get('size_evidence',{}).get('measurement',{}).get('diagnostics',{}).get('washer_secondary')


def render(path, image_path, before, after, reference_status, candidate_status):
    x1,y1,x2,y2 = [before[k] for k in ('xmin','ymin','xmax','ymax')]
    pad = max(24,round(max(x2-x1,y2-y1)*.35))
    with Image.open(image_path) as original:
        roi = original.convert('RGB').crop((max(0,int(x1)-pad),max(0,int(y1)-pad),
            min(original.width,math.ceil(x2)+pad),min(original.height,math.ceil(y2)+pad)))
    factor = min(460/roi.width,410/roi.height)
    original = roi.resize((round(roi.width*factor),round(roi.height*factor)))
    canvas = Image.new('RGB',(1000,620),'#15202a')
    canvas.paste(original,(12,55))
    canvas.paste(original,(512,55))
    draw = ImageDraw.Draw(canvas)
    original_evidence = before.get('size_evidence',{})
    new_evidence = after.get('size_evidence',{})
    draw.text((12,12),f'{image_path.stem} | object {before["detection_id"]} | {reference_status} -> {candidate_status}',fill='white')
    draw.text((12,32),'Original ROI / frozen evidence', fill='white')
    draw.text((512,32),'Secondary: fitted ellipse and accepted / rejected edge points', fill='white')
    draw.text((12,478),original_evidence.get('conclusion',''),fill='white')
    draw.text((12,496),(original_evidence.get('reason') or '')[:73],fill='white')
    draw.text((512,478),new_evidence.get('conclusion',''),fill='white')
    evidence = (diagnostic(after) or {}).get('evidence',{})
    draw.text((512,496),evidence.get('reason','') or 'Observed edges; provisional dimensions',fill='white')
    for row, (edge,color) in enumerate((('outer','cyan'),('inner','orange'))):
        fit = evidence.get(edge,{})
        retained = {tuple(pt) for pt in fit.get('inliers_xy',[])}
        for point in evidence.get(edge+'_candidates_xy',[]):
            x,y = 512+point[0]*factor,55+point[1]*factor
            draw.ellipse((x-1,y-1,x+1,y+1),fill=color if tuple(point) in retained else 'red')
        if fit:
            theta = math.radians(fit['angle_deg'])
            a,b = fit['semi_axes_px']
            cx,cy = fit['center_xy']
            curve = []
            for t in np.linspace(0,2*np.pi,121):
                x = cx+a*np.cos(t)*np.cos(theta)-b*np.sin(t)*np.sin(theta)
                y = cy+a*np.cos(t)*np.sin(theta)+b*np.sin(t)*np.cos(theta)
                curve.append((512+x*factor,55+y*factor))
            draw.line(curve,fill=color,width=2)
            dim = new_evidence.get('measurement',{}).get('dimensions',{}).get(edge+'_diameter',{})
            mm = f'{dim["mm_estimate"]:.2f} mm' if dim else 'dimension unavailable'
            draw.text((512,516+row*19),f'{edge}: {mm}, RMS {fit["rms_px"]:.2f}px, sectors {fit["angular_sectors"]}/24',fill=color)
    draw.text((12,589),'Frozen masks and contour pixels unavailable. Red marks unused edge candidates.',fill='white')
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    data = ROOT/'datasets/mechanical_components_v2/public/validation'
    if read(run/'experiment.json')['split']!='validation':
        parser.error('Expected a Val80 run')
    truth = {r['image_id']:r for r in rows(data/'ground_truth_images.csv')}
    gt_objects = rows(data/'ground_truth_objects.csv')
    # Only unambiguous single-ID0 images with a washer-specific capture label.
    wrong_washer = {n for n,r in truth.items()
        if r['non_catalogue_type']=='M4_small_washer' and int(r['non_catalogue_count'])==1}
    gt_id0_keys = {(r['image_id'],r['object_id']) for r in gt_objects
                   if r['image_id'] in wrong_washer and r['class_id']=='0' and r['ignore']=='0'}
    observations_by_mode = {mode:observations(run,mode) for mode in MODES}
    metrics = {}
    for mode, predictions in observations_by_mode.items():
        assert set(predictions)==set(truth) and len(predictions)==80
        evaluation = run/mode/'evaluation'
        image = read(evaluation/'summary.json')['image_level_details']
        obj = read(evaluation/'object_observations.json')['classes']
        details = read(evaluation/'object_details.json')
        flags = [s for r in predictions.values() for o in r['objects'] if (s:=diagnostic(o))]
        state = Counter(f'{truth[n]["ground_truth_label"]}->{p["status"]}' for n,p in predictions.items())
        times = [float(r['processing_ms']) for r in rows(run/mode/'predictions/timing.csv')]
        metrics[mode] = dict(accuracy=image['all_input_correct_fraction'], coverage=image['eligible_coverage'],
            completed_accuracy=image['completed_accuracy'],
            state={f'{a}->{b}':state[f'{a}->{b}'] for a in ('PASS','FAIL') for b in ('PASS','FAIL','REVIEW')},
            false_pass=image['false_pass']['count'],false_fail=image['false_fail']['count'],
            id0=obj['0'],id5=obj['5'],legal_washer_rejected=sum(e['overlap_true_class']==5
                for e in details['permitted_rejected_as_id0']),
            wrong_washer_support=len(gt_id0_keys),wrong_washer_id0_misses=sum(
                (e['image_id'],str(e['object_id'])) in gt_id0_keys for e in details['non_catalogue_misses']),
            wrong_washer_false_pass=sum(predictions[n]['status']=='PASS' for n in wrong_washer),
            retries=len(flags),reliable_measurements=sum(s['usable_measurement'] for s in flags),
            retry_reasons=dict(Counter(s['evidence']['reason'] or 'MEASURED' for s in flags)),
            median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95,method='linear')))
    reference = observations_by_mode['reference']
    candidate = observations_by_mode['candidate']
    for mode,predictions in observations_by_mode.items():
        for name,prior in reference.items():
            new = predictions[name]
            fields = ('detection_id','detector_class_id','xmin','ymin','xmax','ymax','score')
            assert [[o[k] for k in fields] for o in new['objects']]==[[o[k] for k in fields] for o in prior['objects']]
            for a,b in zip(prior['objects'],new['objects']):
                if a['class_id']==0:
                    assert b['class_id']==0
                if a['detector_class_id']!=5:
                    assert a==b
    transitions = Counter(f'{reference[n]["status"]}->{candidate[n]["status"]}' for n in reference)
    viz = run/'visualizations'
    viz.mkdir(exist_ok=True)
    cases = []
    for stem in FOCUS:
        name = stem+'.jpg'
        prior,new = reference[name],candidate[name]
        pair = next((p for p in zip(prior['objects'],new['objects']) if diagnostic(p[1])),None)
        assert pair, f'Expected washer retry for {name}'
        a,b = pair
        evidence = diagnostic(b)
        cases.append(dict(image_id=name,old=prior['status'],new=new['status'],object_id=a['detection_id'],
            old_reason=evidence['original_reason'],new_reason=evidence['evidence'].get('reason'),
            new_measurement=b['size_evidence'].get('measurement',{}).get('dimensions'),
            new_conclusion=b['size_evidence']['conclusion'],
            other_triggers=new['inspection']['decision_review_reasons']))
        render(viz/(stem+'.png'),data/'images'/name,a,b,prior['status'],new['status'])
    for name in (next(n for n in reference if reference[n]['status']=='PASS'
                 and any(o['class_id']==5 for o in reference[n]['objects'])),sorted(wrong_washer)[0]):
        prior,new = reference[name],candidate[name]
        test_class = '0' if name in wrong_washer else '5'
        pair = next((p for p in zip(prior['objects'],new['objects']) if str(p[0]['class_id'])==test_class),None)
        if pair:
            render(viz/(Path(name).stem+'-control.png'),data/'images'/name,*pair,prior['status'],new['status'])
    report = dict(metrics=metrics,transitions=dict(transitions),focus=cases,
        recovered_true_pass=[n for n in truth if truth[n]['ground_truth_label']=='PASS'
            and reference[n]['status']=='REVIEW' and candidate[n]['status']=='PASS'],
        wrong_washer_support_scope='unambiguous single-ID0 M4_small_washer images only',
        raw_detections_identical=True,protected_id0_preserved=True,non_washer_objects_identical=True)
    save(run/'comparison.json',report)
    print(run/'comparison.json')


if __name__=='__main__':
    main()

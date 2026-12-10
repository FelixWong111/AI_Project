"""Check saved production CLI predictions against the frozen research run.

No inference, sampling or model selection. Run predict.py once per system first.
"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compare(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [path+': keys'] if a.keys()!=b.keys() else [e for k in a for e in compare(a[k],b[k],path+'/'+k)]
    if isinstance(a, list) and isinstance(b, list):
        return [path+': length'] if len(a)!=len(b) else [e for i,(x,y) in enumerate(zip(a,b)) for e in compare(x,y,path+'/'+str(i))]
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return [] if math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-5) else [path]
    return [] if a==b else [path]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/final_production_integration_20261211')
    args=parser.parse_args()
    original={r['image_id']:r for r in map(json.loads,(ROOT/'results/stage3/stage3_final/20261210-seed42/inference_trace.jsonl').read_text().splitlines())}
    truth={r['image_id']:r for r in csv.DictReader((ROOT/'datasets/mechanical_components_v2/stage3_final/ground_truth_images.csv').open())}
    summaries={};cases=[]
    import sys
    sys.path.insert(0,str(ROOT))
    from src.models.baseline3.size_repaired import RepairedSizeBackend
    from types import SimpleNamespace
    from src.work_orders import reference_counts
    for model,mode in [('baseline3','A'),('final','C')]:
        data=json.loads((args.output/model/'diagnostics.json').read_text(encoding='utf-8'))
        correct=false_pass=false_fail=review=exact=0
        rejudge=RepairedSizeBackend.__new__(RepairedSizeBackend)
        rejudge.detector=SimpleNamespace(_params={'max_det':300})
        for row in data['images']:
            name=row['image_id'];r=row['result'];old=original[name]['outcomes'][mode]
            errors=[]
            if r['status']!=old['final']:errors.append('status')
            errors+=compare(r['objects'],old['objects'],'objects')
            errors+=compare(r['counts'],old['observed_counts'],'counts')
            errors+=compare(r['difference'],old['difference'],'difference')
            fg=r['inspection']['foreground']
            errors+=compare(fg['counts_complete'],old['foreground_clear'],'foreground_clear')
            errors+=compare(fg['reason'],old['foreground_reason'],'foreground_reason')
            errors+=compare(' | '.join(r['inspection']['decision_review_reasons']),old['reasons'],'review_reasons')
            errors+=compare(' | '.join(r['inspection']['decision_failure_reasons']),old['failures'],'failure_reasons')
            support=r['inspection']['foreground'].get('measured_shape_support',[])
            for a,b in zip(support,old['foreground_support']):
                errors+=compare(a,{k:v for k,v in b.items() if k!='support_fraction'},'foreground_support')
            expected=dict(reference_counts(),**{'5':2})
            changed=rejudge.rejudge(r,expected)
            assert changed['objects']==r['objects'] and changed['counts']==r['counts']
            if r['counts']['0']:assert changed['status']=='FAIL'
            gold=truth[name]['ground_truth_label']
            correct+=r['status']==gold;false_pass+=gold=='FAIL' and r['status']=='PASS'
            false_fail+=gold=='PASS' and r['status']=='FAIL';review+=r['status']=='REVIEW'
            names=('long_screw_count','thick_screw_count','thin_screw_count','hex_nut_count','flat_washer_count')
            exact+=all(r['counts'][k]==int(truth[name][field]) for k,field in zip('12345',names))
            cases.append(dict(model=model,image_id=name,status=r['status'],differences=errors))
        summaries[model]=dict(images=len(data['images']),correct=correct,false_pass=false_pass,false_fail=false_fail,review=review,
                              exact_count_vectors=exact, count_vector_accuracy=exact/len(data['images']),
                              difference_images=sum(bool(r['differences']) for r in cases if r['model']==model),rejudge_checks=len(data['images']))
    receipt=dict(tolerance=dict(absolute=1e-5,relative=1e-7),summary=summaries,cases=cases,camera='NOT_RUN',
                 metric_scope='All 38 inputs, including REVIEW; existing evaluator decided-subset rates are separate.')
    (args.output/'consistency.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))
    if any(r['difference_images'] for r in summaries.values()):raise SystemExit('Prediction differences; inspect consistency.json')


if __name__=='__main__':main()

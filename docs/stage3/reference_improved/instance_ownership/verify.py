"""Reconcile the ownership experiment without running detection or segmentation."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
MODES=('O0','O1','O2','O3','O4')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    freeze=load(HERE/'freeze.json')
    check=load(HERE/'val_receipt.json')
    assert check['frozen_manifest_sha256']==sha(HERE/'freeze.json')
    assert not check['val_fitting'] and not check['final_stage3_test_accessed']
    for p,h in (freeze['protected']|freeze['development_source_sha256']).items():
        assert sha(ROOT/p)==h,p
    for name,h in freeze['development_results_sha256'].items():
        assert sha(HERE/name)==h,name
    inventory=read('development_inventory.csv')
    assert len(inventory)==len({r['image_id'] for r in inventory})
    assert not any('/test/' in r['path'] or '/sealed/' in r['path'] for r in inventory)
    rows=read('per_instance_results.csv')
    for row in rows:
        if row['scoring_status']!='SCORED':
            assert row['iou']==row['dice']==row['neighbor_contamination']==''
    pcs=read('instance_ownership_metrics.csv')
    assert all(float(r['coverage'])>=0 for r in pcs)
    geo=read('geometry_comparison.csv')
    assert {r['physical_caliper'] for r in geo}=={'NOT_AVAILABLE'}
    # Same paired projection support across methods, with absent calculations
    # explicit. Physical error and relative projection error remain separate.
    groups={}
    for mode in MODES:
        g=[r for r in geo if r['method']==mode]
        groups[mode]={(r['image_id'],r['instance_id'],r['projection_key']) for r in g}
    assert all(v==groups['O0'] for v in groups.values())
    raw=read('val80_per_image.csv')
    assert len(raw)==80*len(MODES)
    refs={r['image_id']:r for r in raw if r['method']=='O0'}
    assert len(refs)==80
    sys=read('system_regression.csv')
    for row in sys:
        sel=[r for r in raw if r['method']==row['method']]
        assert len({r['image_id'] for r in sel})==len(sel)==80
        c=Counter((r['truth'],r['status']) for r in sel)
        assert float(row['accuracy'])==(c['PASS','PASS']+c['FAIL','FAIL'])/80
        assert int(row['false_pass'])==c['FAIL','PASS']
        assert int(row['false_fail'])==c['PASS','FAIL']
        assert int(row['review'])==sum(r['status']=='REVIEW' for r in sel)
        assert int(row['id0_wrong_pass'])==sum(int(r['id0_truth'])>0 and r['status']=='PASS' for r in sel)
    for row in raw:
        assert row['count_vector']==refs[row['image_id']]['count_vector']
        assert row['id0']==refs[row['image_id']]['id0']
    names=('development_inventory.csv','per_instance_results.csv','geometry_comparison.csv',
           'instance_ownership_metrics.csv','development_system_per_image.csv','development_system.csv',
           'joint_separation.csv','val80_per_image.csv','system_regression.csv','val_receipt.json')
    receipt=dict(val_rows=len(raw),dev_scenes=len(inventory),segmentation_rows=len(rows),geometry_rows=len(geo),
        labelled_targets=len({r['instance_id'] for r in rows if r['mask_ground_truth']=='POLYGON'}),
        no_mask_ground_truth_rows=sum(r['mask_ground_truth']=='NO_MASK_GROUND_TRUTH' for r in rows),
        intact_frozen_input_count=len(freeze['protected']|freeze['development_source_sha256']),
        output_sha256={name:sha(HERE/name) for name in names},
        overlays_sha256={p.name:sha(p) for p in sorted((HERE/'overlays').glob('*.jpg'))},
        validation_report_sha256=sha(HERE/'val_receipt.json'),
        projection_unit='original-image pixels',physical_caliper_metrics='NOT_AVAILABLE')
    (HERE/'verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print({k:v for k,v in receipt.items() if 'sha256' not in k})


if __name__=='__main__':
    main()

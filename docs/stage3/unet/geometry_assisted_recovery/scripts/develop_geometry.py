"""Freeze shape envelopes and agreement limits using only existing development evidence."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha, write_csv
from scripts.stage3.oracle_contours import create_masks
from scripts.stage3.unet.evaluate_system_ablation import SETTINGS, protect
from recovery import FAMILIES, descriptors

CONFIG=HERE/'configs/experiment_protocol.json'
DATA=ROOT/'data/stage3/unet/dataset_v002'
GEO=HERE.parent/'geometry_aware_optimization/runs/geo-20261206/measurements_cache.json'
PAIRS=ROOT/'outputs/stage3/unet/interval_feasibility/20261206T065511406031Z/development.json'
MODULE_KEYS=dict(W1='outer_diameter',W2='inner_diameter',S1='underhead_length',S2='thread_major_diameter')


def legal_shape_rows():
    train={r['instance_id']:r['split_group'] for r in read_csv(DATA/'splits/split_v002/train.csv')}
    instances={x['instance_id']:x for x in load(DATA/'accepted/instances.json')}
    assert len(train)==127 and all(k in instances for k in train)
    rows=[]
    for instance_id,group in train.items():
        x=instances[instance_id]
        cid=x['class_id']
        if cid not in FAMILIES:
            continue
        labels=('washer_outer','washer_inner') if cid==5 else ('screw_outer','screw_shaft')
        outer,child=(np.array(x['polygons'][label],float) for label in labels)
        d=descriptors(outer,child,x['bbox'])
        outside=None
        if cid!=5:
            try:
                _,_,_,outside=create_masks(outer,child,False)
            except ValueError:
                # Source polygons remain accepted for segmentation; the
                # original measurement implementation cannot use this pair.
                pass
        rows.append(dict(instance_id=instance_id,image_id=x['image_id'],split_group=group,scene=x['scene_group'],
                         class_id=cid,shaft_outside=outside,**d))
    return rows


def measure_reference(out):
    polygons=legal_shape_rows()
    shape={}
    for cid in sorted(FAMILIES):
        family=[r for r in polygons if r['class_id']==cid]
        groups=sorted({r['split_group'] for r in family})
        assert len(groups)>=3
        shape[str(cid)]={}
        for feature in ('box_fill','child_fraction','aspect','solidity'):
            values=[np.median([r[feature] for r in family if r['split_group']==group]) for group in groups]
            a,b=np.percentile(values,[25,75])
            shape[str(cid)][feature]=[max(0.,float(a-3*(b-a))),min(1.,float(b+3*(b-a)))]
    values=[r['shaft_outside'] for r in polygons if r['shaft_outside'] is not None]
    # Never exceed the containment gate already used by the measuring instrument.
    outside=min(.02,float(max(values)))
    archived={r['image_id']:r for r in load(PAIRS)}
    errors=[]
    mask_quality=[]
    differences=defaultdict(list)
    for row in load(GEO):
        prev=archived[row['image']]
        assert prev['split']=='development' and prev['image_path']==row['path']
        for k,v in row['mask_metrics'].items():
            mask_quality.append(dict(image_id=row['image'],channel=k,truth_class=row['cid'],**v))
        for k,raw in row['c0'].items():
            dim=MODULE_KEYS[k]
            manual=row['polygon'].get(dim)
            frozen=prev['methods']['v2']['dimensions'].get(dim,{})
            u_net=raw['value']
            v2=frozen.get('mm_estimate')
            errors.append(dict(image_id=row['image'],scene_id=row['scene'],specimen_id=row['specimen'],
                class_id=row['cid'],dimension=dim,manual_projected_mm=manual,UNet_C0_projected_mm=u_net,
                v2_projected_mm=v2,UNet_delta=None if u_net is None or manual is None else u_net-manual,
                v2_delta=None if v2 is None or manual is None else v2-manual,ROI=row['roi_route']))
            if (manual is not None and u_net is not None and v2 is not None
                and row['cid']!='0' and row['roi_route']=='FROZEN_YOLO'):
                differences[dim].append(abs(u_net-v2))
    assert set(differences)==set(MODULE_KEYS.values()) and min(map(len,differences.values()))>=3
    agreement={k:float(np.percentile(v,95)) for k,v in differences.items()}
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'development_polygon_features.csv',polygons)
    write_csv(out/'geometry_measurements.csv',errors)
    write_csv(out/'development_mask_metrics.csv',mask_quality)
    protocol=load(CONFIG)
    parameters=ROOT/protocol['c5_offsets']
    checkpoint=ROOT/load(SETTINGS)['checkpoint']
    before=protect(checkpoint)
    config=dict(shape=shape,shaft_outside_fraction=outside,offsets=load(parameters)['offsets'],
        agreement=agreement,agreement_n={k:len(v) for k,v in differences.items()},
        polygon_fit_targets=dict(Counter(r['class_id'] for r in polygons)),protected=before,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (
            CONFIG,parameters,GEO,PAIRS,SETTINGS,HERE/'scripts/recovery.py',Path(__file__).resolve())})
    save(out/'freeze.json',config)
    print('Fitted Polygon gates:',config['polygon_fit_targets'],'agreement:',agreement)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    measure_reference(HERE/'results'/args.run_id)

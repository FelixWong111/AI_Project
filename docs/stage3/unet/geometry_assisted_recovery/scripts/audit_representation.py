"""Explain the locked shape gate without modifying it or re-evaluating Val80."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from develop_geometry import DATA, GEO, HERE, PAIRS, load, read_csv, sha, write_csv
from recovery import descriptors
from scripts.stage3.unet.v002_evaluate import largest_outline
from src.stage3.unet.dataset import Roi


def audit_structure(base):
    annotations={r['instance_id']:r for r in load(DATA/'accepted/instances.json')}
    records={r['image_id']:r for r in load(PAIRS)}
    result=[]
    with np.load(GEO.parent/'frozen_masks.npz',allow_pickle=False) as cache:
        for g in load(GEO):
            if g['cid']!='5' or not g['mask_sha256']:
                continue
            a=annotations[g['instance']]
            roi=Roi.from_box(records[g['image']]['box'],(a['width'],a['height']),192,.18)
            points=[np.asarray(a['polygons'][k],float) for k in ('washer_outer','washer_inner')]
            geometry=[]
            for shape in points:
                mask=np.zeros((roi.side,roi.side),np.uint8)
                cv2.fillPoly(mask,[np.rint(16*roi.project(shape)).astype(np.int32)],1,shift=4)
                geometry.append(largest_outline(roi.unletterbox(mask))[0])
            name=Path(g['image']).stem
            packed=cache[name+'_packbits']
            assert hashlib.sha256(packed.tobytes()).hexdigest()==g['mask_sha256']
            shape=tuple(cache[name+'_shape'])
            predicted=[largest_outline(m)[0] for m in np.unpackbits(packed,count=int(np.prod(shape))).reshape(shape)]
            descr=[descriptors(*pair,records[g['image']]['box']) for pair in (points,geometry,predicted)]
            results={}
            for representation,features in zip(('vector_polygon','polygon_unletterboxed','unet_unletterboxed'),descr,strict=True):
                results.update({representation+'_'+key:features[key] for key in ('child_fraction','solidity')})
            result.append(dict(image_id=g['image'],scene_id=g['scene'],**results))
    write_csv(base/'representation_audit.csv',result)


def audit_nine(base):
    val=base/'val80'
    frozen=load(base/'freeze.json')
    assert load(val/'receipt.json')['freeze_sha256']==sha(base/'freeze.json')
    names={r['image_id'] for r in read_csv(val/'nine_image_sources.csv')}
    output=[]
    for row in load(val/'evidence_trace.json'):
        if row['variant']!='B' or row['image_id'] not in names:
            continue
        for e in row['events']:
            if e['class_id']!=5:
                continue
            measured=e.get('raw')
            dims=measured.get('dimensions',{}) if measured else {}
            diagnostic,source={},''
            if measured and measured['status']=='MEASURED_CANDIDATE':
                q=measured['diagnostics']
                a,b=frozen['offsets']
                diagnostic=dict(C5_outer_projected_mm=min(q['outer']['axes_mm'])+a,
                                C5_inner_projected_mm=max(q['inner']['axes_mm'])+b)
                source='PROJECTION_DIAGNOSTIC_ONLY'
            output.append(dict(image_id=row['image_id'],detection_id=e['detection_id'],
                C0_outer_projected_mm=dims.get('outer_diameter',{}).get('mm_estimate'),
                C0_inner_projected_mm=dims.get('inner_diameter',{}).get('mm_estimate'),
                geometry_gate=e.get('shape_gate'),role=source,**diagnostic))
    assert len(output)==len(names)
    write_csv(val/'nine_measurement_values.csv',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    base=HERE/'results'/parser.parse_args().run_id
    audit_structure(base)
    audit_nine(base)

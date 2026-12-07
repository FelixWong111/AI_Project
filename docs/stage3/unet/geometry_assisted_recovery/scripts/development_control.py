"""Inject missing geometry in qualified development views to exercise the real v2 adapter."""
import argparse
from copy import deepcopy
import hashlib
from pathlib import Path

import cv2
import numpy as np

from develop_geometry import GEO, HERE, PAIRS, ROOT, SETTINGS, load, protect, read_csv, save, sha, write_csv
from recovery import execute, geometry_evidence, native_measurement, supports_band
from src.improvements.unet_system_ablation import BOX
from src.models.baseline1.features import load_image_bgr
from src.models.baseline3.inference import _observations
from src.p07_bridge import load_backend
from src.stage3.unet.dataset import Roi


def verify(run_id):
    cv2.setNumThreads(2)
    base=HERE/'results'/run_id
    frozen=load(base/'freeze.json')
    settings=load(SETTINGS)
    checkpoint=ROOT/settings['checkpoint']
    assert protect(checkpoint)==frozen['protected']
    native=load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    archive={r['image_id']:r for r in load(PAIRS)}
    image_cache={r['image']:r for r in load(GEO)}
    qualified=[r for r in read_csv(base/'development_geometry_quality.csv')
               if r['decision_support']=='True' and r['ROI']=='FROZEN_YOLO' and r['true_class']!='0']
    assert qualified
    rows=[]
    network={'side':192,'padding':.18}
    with np.load(GEO.parent/'frozen_masks.npz',allow_pickle=False) as cache:
        for k in qualified:
            name=k['image_id']
            record=archive[name]
            entry=image_cache[name]
            path=(ROOT/entry['path']).resolve()
            assert path.parent==(ROOT/'datasets/mechanical_components_v2/size_special/development').resolve()
            assert sha(path)==entry['sha']
            frame=load_image_bgr(str(path))
            h,w=frame.shape[:2]
            raw=_observations([[o[x] for x in (*BOX,'score','class_id')] for o in record['raw_objects']],w,h)
            detected=[o for o in raw['objects'] if [o[x] for x in BOX]==record['box']
                      and str(o['class_id'])==k['true_class']]
            if len(detected)!=1:
                rows.append(dict(image_id=name,outcome='NO_EXACT_CATALOGUE_MATCH_IN_YOLO_ARCHIVE'))
                continue
            obj=detected[0]
            cid=obj['class_id']
            assert cid in (1,2,3,5)
            expected={str(j):int(j==cid) for j in range(1,6)}
            normal,_,baseline,_=execute(native,frame,raw,expected)
            idx=obj['detection_id']
            injected=deepcopy(baseline)
            injected[idx].update(status='UNMEASURABLE',reason='DEVELOPMENT_INJECTED_GEOMETRY_FAILURE',
                                 dimensions={},contours_xy=[])
            failure,original,_,_=execute(native,frame,raw,expected,injected)
            assert 'NO_TRUSTED_GEOMETRIC_SUPPORT' in failure['inspection']['foreground']['reason']
            stem=path.stem
            bits=cache[stem+'_packbits']
            assert hashlib.sha256(bits.tobytes()).hexdigest()==entry['mask_sha256']
            shape=tuple(cache[stem+'_shape'])
            outer,child=np.unpackbits(bits,count=int(np.prod(shape))).reshape(shape)
            roi=Roi.from_box(record['box'],(w,h),network['side'],network['padding'])
            e=geometry_evidence(native,frame,(roi,outer,child),obj,raw['objects'],settings,network,frozen)
            assert not supports_band(native,e,cid)
            injected[idx]=native_measurement(e,obj,roi)
            final,new,_,timing=execute(native,frame,raw,expected,injected,{idx:e},original)
            assert np.array_equal(original.mask,new.mask) and new.supports[idx].sum()>0
            final_reason=final['inspection']['foreground']['reason']
            assert f'object {idx}: NO_TRUSTED_GEOMETRIC_SUPPORT' not in final_reason
            rows.append(dict(image_id=name,class_id=cid,outcome='ADAPTER_EXECUTED',
                native_status=normal['status'],injected_status=failure['status'],recovered_status=final['status'],
                old_residual=int(original.residual.sum()),new_residual=int(new.residual.sum()),
                support_core=int(new.supports[idx].sum()),rerun_foreground_ms=timing['original_foreground_ms'],
                residual_before=failure['inspection']['foreground']['reason'],residual_after=final_reason))
    assert any(r['outcome']=='ADAPTER_EXECUTED' for r in rows)
    assert protect(checkpoint)==frozen['protected']
    write_csv(base/'development_injected_control.csv',rows)
    save(base/'development_injected_receipt.json',dict(executed=sum(r['outcome']=='ADAPTER_EXECUTED' for r in rows),
        recovered=sum(r.get('injected_status')=='REVIEW' and r.get('recovered_status')=='PASS' for r in rows),
        experiment='Train-only injected missing original geometry; same frozen YOLO objects and cached U-Net prediction; not a natural recovery benchmark'))
    print(rows,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    verify(parser.parse_args().run_id)

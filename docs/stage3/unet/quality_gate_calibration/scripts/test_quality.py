"""Independent regressions for aligned masks and selection boundaries."""
from types import SimpleNamespace
import numpy as np
import pytest

from develop import ROOT, dev_path, partitions
from quality import quality_gate, rasterize, metrics, local_box
from recovery import targets
from src.stage3.unet.dataset import Roi


def sample():
    theta=np.linspace(0,2*np.pi,72,endpoint=False)
    circle=np.column_stack((np.cos(theta),np.sin(theta)))
    obj=dict(xmin=19,ymin=19,xmax=97,ymax=97,class_id=5,detection_id=0)
    roi=Roi.from_box([19,19,97,97],(128,128),192,.18)
    data={'family':'legal_washer','polygons':{'washer_outer':58+32*circle,'washer_inner':58+12*circle}}
    return obj,roi,data


def test_same_roi_mask_is_repeatable_and_invertible():
    obj,roi,data=sample()
    a,b=rasterize(data,roi)
    p,q=rasterize(data,roi)
    assert (a==p).all() and (b==q).all()
    assert np.max(np.abs(roi.inverse(roi.project(data['polygons']['washer_outer']))-data['polygons']['washer_outer']))<1e-10
    assert a.shape==(roi.height,roi.width)
    assert metrics(a,b,local_box(obj,roi),5)['hole_count']==1


@pytest.mark.parametrize('damage',['broken','overlap','border','missing_hole'])
def test_rejects_structurally_unreliable_masks(damage):
    obj,roi,data=sample()
    outer,child=rasterize(data,roi)
    peers=[obj]
    assert quality_gate(roi,outer,child,obj,peers)==''
    if damage=='broken':
        middle=outer.shape[1]//2
        outer[:,middle-2:middle+2]=0
    elif damage=='overlap':
        peers+= [obj|{'detection_id':2,'xmin':68}]
    elif damage=='border':
        outer[0,:]=1
    else:
        child[:]=0
    assert quality_gate(roi,outer,child,obj,peers)


def test_calibration_allowlist_excludes_val_and_groups_do_not_overlap():
    with pytest.raises(AssertionError):
        dev_path({'original_image_path':'datasets/mechanical_components_v2/public/validation/images/A067.jpg'})
    rows=partitions()
    fit={r['group'] for r in rows if r['partition']=='fit'}
    hold={r['group'] for r in rows if r['partition']=='validation'}
    assert fit and hold and not (fit & hold)


@pytest.mark.parametrize('status,n0',[('PASS',0),('FAIL',0),('FAIL',1),('REVIEW',1)])
def test_original_hard_decisions_and_id0_never_take_over(status,n0):
    obj,_,_=sample()
    ref=dict(status=status,non_catalogue_count=n0,difference={'5':0},
             inspection=dict(calibration_compatible=True,foreground={'background_usable':True}),
             objects=[obj])
    assert targets({'objects':[obj]},ref,{},'B')==[]

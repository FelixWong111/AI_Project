"""Independent unit regressions for local attribution and frozen fallback."""
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from foreground_guard import Capture, LocalEvidence, candidate, evidence, explain


def sample():
    y,x=np.ogrid[:64,:64]
    disk=(x-32)**2+(y-32)**2<=14**2
    hole=(x-32)**2+(y-32)**2<=5**2
    box=np.zeros(disk.shape,bool)
    box[16:48,16:48]=True
    return LocalEvidence('',{},disk&~hole,hole,box,np.zeros(disk.shape,bool),
                         c5_reason='C5_SUPPORTS_FROZEN_BANDS')


def capture(mask):
    c=Capture()
    c.mask=c.residual=mask.astype(np.uint8)
    c.components=cv2.connectedComponentsWithStats(c.residual,connectivity=8)
    return c


@pytest.mark.parametrize('scene',['normal','shadow','reflection','aperture','omitted','neighbor'])
def test_local_explanation_preserves_original_unexplained_regions(scene):
    e=sample()
    mask=e.metal.copy()
    if scene=='shadow':
        mask[32:35,45:55]=True
    elif scene=='reflection':
        mask[29:32,22:25]=False
    elif scene=='aperture':
        mask|=e.aperture
    elif scene=='omitted':
        mask[3:11,7:16]=True
    elif scene=='neighbor':
        e.peers[26:39,41:47]=True
        e.metal&=~e.peers
    x=explain(capture(mask),e,30)
    assert x['clear']==(scene in ('normal','reflection'))
    if scene in ('shadow','omitted'):
        assert x['outside_box_px']>0
    if scene=='aperture':
        assert x['hole_residual_px']>0


def test_rejects_masks_with_inconsistent_coordinates():
    obj=dict(xmin=10,ymin=10,xmax=40,ymax=40)
    roi=SimpleNamespace(top=0,left=0,height=8,width=8)
    got=evidence((64,64),None,(roi,np.ones((8,8)),np.zeros((8,8))),obj,[obj],{},None,[],{'side':192,'padding':.18})
    assert got.reason=='ROI_COORDINATE_MISMATCH'


@pytest.mark.parametrize('shape',['empty','fragmented','oversegmented','peer'])
def test_bad_mask_shape_has_no_clearance(shape):
    from src.stage3.unet.dataset import Roi
    obj=dict(xmin=13,ymin=13,xmax=50,ymax=50,class_id=5,detection_id=0)
    peer=dict(xmin=42,ymin=20,xmax=60,ymax=44,class_id=4,detection_id=1)
    peer2=dict(xmin=55,ymin=55,xmax=60,ymax=61,class_id=4,detection_id=1)
    roi=Roi.from_box([obj[k] for k in ('xmin','ymin','xmax','ymax')],(64,64),192,.18)
    outer=np.zeros((roi.height,roi.width),np.uint8)
    hole=outer.copy()
    cv2.circle(outer,(24,24),16,1,-1)
    cv2.circle(hole,(24,24),5,1,-1)
    if shape=='empty':
        outer[:]=0
    elif shape=='fragmented':
        outer[2:4,2:4]=1
    elif shape=='oversegmented':
        cv2.circle(outer,(24,24),23,1,-1)
    native=SimpleNamespace(calibration={'px_per_mm':[35.75,35.75]},
        selection={'selected':{'5':{'parameters':{'circle_axis_ratio':.8,'circle_residual_fraction':.15}}},'bands':{'5':{
            'outer_diameter':{'min_mm':.30,'max_mm':2.},'inner_diameter':{'min_mm':.1,'max_mm':.4}}}},
        specifications=[{'class_id':5,'dimensions':{}}])
    e=evidence((64,64),capture(sample().metal),(roi,outer,hole),obj,[obj,peer if shape=='peer' else peer2],
               {'box_edge_allowance_px':2,'minimum_box_ownership':.98},native,
               [0.,0.],{'side':192,'padding':.18})
    assert e.reason=={'empty':'EMPTY_OR_FRAGMENTED_COMPONENT','fragmented':'EMPTY_OR_FRAGMENTED_COMPONENT',
                      'oversegmented':'OUTER_CONTOUR_OUTSIDE_DETECTION','peer':'PEER_INTERSECTION'}[shape]


def scene(status='REVIEW',id0=0,other=''):
    target={'detection_id':0,'size_evidence':{'conclusion':'UNMEASURABLE','reason':'SIZE','details':[]}}
    reference=dict(status=status, non_catalogue_count=id0, difference={'5':0}, expected_counts={'5':1},
        objects=[target],inspection=dict(calibration_compatible=True,
            foreground=dict(background_usable=True,reason='UNMATCHED_FOREGROUND'),
            review_reasons=['UNMATCHED_FOREGROUND','object 0: SIZE []']+([other] if other else [])))
    return reference,target


def rejudge(row, order):
    row['status']='REVIEW' if row['inspection']['review_reasons'] else 'PASS'
    return row


def test_joint_evidence_only_resolves_its_own_uncertainty():
    native=SimpleNamespace(rejudge=rejudge)
    ref,target=scene()
    for mode,status in [('F2','REVIEW'),('F3','PASS')]:
        result,_=candidate(native,ref,target,sample(),{'clear':True},mode,{})
        assert result['status']==status
    ref,target=scene(other='object 1: OTHER_SIZE []')
    result,_=candidate(native,ref,target,sample(),{'clear':True},'F3',{})
    assert result['status']=='REVIEW'


@pytest.mark.parametrize('problem',['id0','inference','count','background','unexplained','original_pass'])
def test_frozen_decision_fallback(problem):
    statuses={'id0':'FAIL','original_pass':'PASS'}
    ref,target=scene(statuses.get(problem,'REVIEW'),int(problem=='id0'))
    e=sample()
    if problem=='inference':
        e.reason='UNET_EVIDENCE_ERROR'
    elif problem=='count':
        ref['difference']['5']=1
    elif problem=='background':
        ref['inspection']['foreground']['background_usable']=False
    result,_=candidate(None,ref,target,e,{'clear':problem!='unexplained'},'F3',{})
    assert result is ref


def test_unet_runtime_failure_leaves_no_candidate_evidence():
    from run_guard_experiment import observe

    def fail(*args):
        raise RuntimeError('inference failed')

    study=SimpleNamespace(predict_masks=fail)
    mask,e,x,_=observe(study,np.zeros((40,40,3),np.uint8),None,{'objects':[]},{},[0.,0.])
    assert mask is None and x is None and e.reason=='UNET_EVIDENCE_ERROR'

"""Synthetic geometry checks and frozen-v2 injection contract."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.improvements import washer_verification as candidate
from src.models.baseline3 import size_repaired as v2


CONFIG = json.loads(Path('config/improvements/washer_verification.json').read_text())
BOX = (60, 60, 220, 220)
SCALE = [10., 10.]


def annulus(inner=26, outer=80):
    image = np.full((280, 280, 3), 220, np.uint8)
    cv2.circle(image, (140, 140), outer, (55,)*3, -1)
    if inner:
        cv2.circle(image, (140, 140), inner, (220,)*3, -1)
    return image


def measure(image, scale=SCALE, box=BOX, peers=()):
    return candidate.verify_washer(image, scale, box, peers, CONFIG)


class WasherVerificationTests(unittest.TestCase):
    def test_clear_ring(self):
        result, evidence = measure(annulus())
        self.assertEqual(evidence['reason'], '')
        self.assertAlmostEqual(result['dimensions']['outer_diameter']['mm_estimate'], 16., delta=.3)
        self.assertAlmostEqual(result['dimensions']['inner_diameter']['mm_estimate'], 5.2, delta=.3)

    def test_missing_inner_arc(self):
        image = annulus()
        cv2.ellipse(image, (140,140),(31,31),0,5,49,(55,)*3,-1)
        result, evidence = measure(image)
        self.assertIsNotNone(result, evidence.get('reason'))
        self.assertAlmostEqual(result['dimensions']['inner_diameter']['mm_estimate'], 5.2, delta=.35)

    def test_missing_outer_arc_with_neighbor_exclusion(self):
        image = annulus()
        cv2.rectangle(image,(210,112),(253,168),(55,)*3,-1)
        result, evidence = measure(image,peers=[(211,112,253,168)])
        self.assertIsNotNone(result, evidence.get('reason'))
        self.assertAlmostEqual(result['dimensions']['outer_diameter']['mm_estimate'], 16., delta=.35)

    def test_outlier_rays(self):
        image = annulus()
        for angle in range(0,360,60):
            pos = (140 + round(47*np.cos(np.deg2rad(angle))), 140 + round(47*np.sin(np.deg2rad(angle))))
            cv2.circle(image,pos,5,(245,)*3,-1)
        result, evidence = measure(image)
        self.assertIsNotNone(result, evidence.get('reason'))
        self.assertAlmostEqual(result['dimensions']['inner_diameter']['mm_estimate'], 5.2, delta=.35)

    def test_wrong_size_passes_to_original_rejection_rule(self):
        result, _ = measure(annulus(inner=18))
        bands = json.loads(Path('models/release/baseline3/selection.json').read_text())['bands']
        conclusion, _, _ = v2.assess(result,5,bands)
        self.assertEqual(conclusion,'OUTSIDE_DEVELOPMENT_BAND')

    def test_no_hole_or_background_returns_unmeasurable(self):
        for image in (annulus(inner=0),np.full((280,280,3),220,np.uint8)):
            self.assertIsNone(measure(image)[0])

    def test_invalid_input(self):
        self.assertIsNone(measure(annulus(),box=(-3,0,220,220))[0])
        self.assertIsNone(measure(np.empty((0,0,3),dtype=np.uint8))[0])
        self.assertIsNone(measure(annulus(),scale=[0,10])[0])
        self.assertIsNone(measure(annulus(),scale=[10,14])[0])

    def test_isolated_disabled_and_id0_never_enters_measurement(self):
        from src.p07_bridge import ObjectBackend
        native = object.__new__(v2.RepairedSizeBackend)
        native.metadata={}
        native.calibration={'frame_size':[280,280],'px_per_mm':SCALE,'relative_conservative_scale_envelope':.07}
        native.specifications=[]
        native.rejudge=lambda result, expected: v2.SizeDevelopmentBackend.rejudge(native, result, expected)
        native.detector=type('Detector',(),{'_params':{'max_det':300}})()
        native.foreground=None
        backend=ObjectBackend(native,'baseline3')
        raw={'objects':[{'class_id':0,'detection_id':0,'xmin':60,'ymin':60,'xmax':220,'ymax':220,'score':.9}]}
        work_order=dict.fromkeys('12345',0)
        self.assertIs(candidate.install(backend, CONFIG), backend)
        self.assertNotIn('process_observations',vars(native))
        with patch.object(v2,'foreground_conservation',return_value={'counts_complete':True}), patch.object(
                candidate,'verify_washer',side_effect=AssertionError('ID0 must never enter the retry')):
            ref=native.process_observations(annulus(),raw,work_order)
            candidate.install(backend, dict(CONFIG,enabled=True))
            actual=native.process_observations(annulus(),raw,work_order)
        self.assertEqual(actual,ref)
        self.assertEqual(actual['status'],'FAIL')
        self.assertIs(v2.RepairedSizeBackend.process_observations.__globals__,vars(v2))

    def test_recovered_washer_cannot_revoke_other_objects_confirmed_size_rejection(self):
        from src.p07_bridge import ObjectBackend
        native = object.__new__(v2.RepairedSizeBackend)
        native.metadata = {}
        native.calibration = {'frame_size':[280,280],'px_per_mm':SCALE,'relative_conservative_scale_envelope':.07}
        native.specifications = []
        native.selection = {'selected': {k:{'parameters':{}} for k in ('1','5')}, 'bands':{'2':{},'5':{}}}
        native.detector = type('Detector',(),{'_params':{'max_det':300}})()
        native.foreground = None
        raw = {'objects':[
            {'class_id':2,'detection_id':0,'xmin':20,'ymin':30,'xmax':90,'ymax':80},
            {'class_id':5,'detection_id':1,'xmin':60,'ymin':60,'xmax':220,'ymax':220},
        ]}
        order = dict.fromkeys('12345',0)
        order['5'] = 1

        def measurement(_roi, cid, *_args, **_kwargs):
            if cid==5:
                return {'status':'UNMEASURABLE','reason':'ELLIPSE_SUPPORT_DEGENERATE','diagnostics':{},'dimensions':{}}
            return measured()

        def measured():
            return {'status':'MEASURED_CANDIDATE','reason':'','diagnostics':{},'dimensions':{},
                    'contours_xy': [[[10,10],[20,20],[30,10]]]}

        def assess(evidence, cid, *_args):
            if cid==2:
                return 'OUTSIDE_DEVELOPMENT_BAND', ['diameter'], {}
            return ('WITHIN_DEVELOPMENT_BAND' if evidence['status']=='MEASURED_CANDIDATE' else 'UNMEASURABLE'), [], {}

        def foreground(_provider, _frame, _raw, supports):
            return dict(counts_complete=False, reason='TEST_OVERLAP', ambiguous_detection_ids=[0,1] if 1 in supports else [])

        with patch.object(v2,'measure_object',side_effect=measurement), patch.object(v2,'assess',side_effect=assess), patch.object(
                v2,'foreground_conservation',side_effect=foreground), patch.object(
                candidate,'verify_washer',side_effect=lambda *_: (measured(),{})):
            reference = native.process_observations(annulus(),raw,order)
            candidate.install(ObjectBackend(native,'baseline3'),dict(CONFIG,enabled=True))
            result = native.process_observations(annulus(),raw,order)
        self.assertEqual(reference['objects'][0],result['objects'][0])
        self.assertEqual(result['objects'][0]['class_id'],0)
        self.assertEqual(result['status'],'FAIL')

"""Interface tests only; synthetic observations are not model accuracy evidence."""
import copy
from types import SimpleNamespace
import unittest
import os
import numpy as np

from src.adapters.final import FinalBackend
from src.models.baseline3.size_repaired import RepairedSizeBackend
from src.p07_bridge import validate_result
from src.work_orders import reference_counts


def result(classes):
    objects = [dict(detection_id=i,class_id=c,xmin=1.,ymin=1.,xmax=3.,ymax=3.,score=.8)
               for i,c in enumerate(classes)]
    return dict(objects=objects,inspection=dict(failure_reasons=[],review_reasons=[]))


class FinalAdapterTests(unittest.TestCase):
    def backend(self):
        b=FinalBackend.__new__(FinalBackend)
        native=RepairedSizeBackend.__new__(RepairedSizeBackend)
        native.detector=SimpleNamespace(_params={'max_det':300})
        b.native=native;b.metadata={'model_version':'test'}
        return b

    def test_work_order_rejudge_does_not_change_observations(self):
        b=self.backend();original=b.rejudge(result([1,2,3,4,5]),reference_counts())
        changed=b.rejudge(original,dict(reference_counts(), **{'5':2}))
        self.assertEqual((original['status'],changed['status']),('PASS','FAIL'))
        for key in ('objects','counts','non_catalogue_count'):
            self.assertEqual(original[key],changed[key])
        self.assertEqual(b.rejudge(changed,reference_counts())['status'],'PASS')

    def test_id0_hard_fail_including_only_id0_and_zero_order(self):
        b=self.backend()
        for classes in ([0],[0,1,2,3,4,5]):
            for order in (reference_counts(),dict.fromkeys('12345',0)):
                r=b.rejudge(result(classes),order)
                self.assertEqual(r['status'],'FAIL')
                validate_result(r,'final',(10,10,3))

    def test_missing_extra_empty_and_no_fabricated_probability(self):
        b=self.backend()
        for classes in ([1,2,3,4],[1,2,3,4,5,5],[]):
            r=b.rejudge(result(classes),reference_counts())
            self.assertEqual(r['status'],'FAIL');self.assertIsNone(r['prediction_score'])
        self.assertEqual(b.rejudge(result([]),dict.fromkeys('12345',0))['status'],'PASS')

    def test_review_error_priority_and_invalid_orders(self):
        b=self.backend();r=result([1,2,3,4,5]);r['inspection']['review_reasons']=['UNTRUSTED_GEOMETRY']
        self.assertEqual(b.rejudge(r,reference_counts())['status'],'REVIEW')
        r['inspection']['failure_reasons']=['CONFIRMED_SIZE_MISMATCH']
        self.assertEqual(b.rejudge(r,reference_counts())['status'],'FAIL')
        for order in ({},dict(reference_counts(), **{'1':-1}),dict(reference_counts(), **{'1':1.5})):
            with self.assertRaises(ValueError):b.rejudge(r,order)

    def test_invalid_frame_is_error_before_model_execution(self):
        b=self.backend()
        with self.assertRaises(ValueError):b.infer(np.zeros((10,10)),reference_counts())


@unittest.skipUnless(os.environ.get('P07_REAL_FINAL') == '1', 'opt-in real runtime checks')
class FinalRealRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path
        from src.p07_bridge import load_backend
        cls.output=Path('outputs/final_production_integration_20261211')
        cfg=json.loads(Path('config/p07.json').read_text())
        cls.backends={m:load_backend('real',m,cfg) for m in ('baseline1','baseline2','baseline3','final')}

    def test_four_real_models_loaded(self):
        for model,b in self.backends.items():
            self.assertFalse(b.is_mock)
            self.assertEqual(b.metadata['model'],model)

    def test_real_worker_cli_and_export_agree(self):
        import json,time
        from src.models.baseline1.features import load_image_bgr
        from src.camera import Frame
        from src.p07_ui import InferenceWorker
        from src.p07_output import export_result
        from scripts.verify_final_production import compare
        b=self.backends['final'];counts=reference_counts()
        image=load_image_bgr('datasets/mechanical_components_v2/stage3_final/images/A179.jpg')
        worker=InferenceWorker()
        try:
            worker.submit(b,'final',Frame(1,image,time.perf_counter(),0,'image'),counts,'pass',1)
            packet=None;deadline=time.perf_counter()+90
            while packet is None and time.perf_counter()<deadline:
                packet=worker.poll();time.sleep(.01)
            self.assertIsNotNone(packet)
            r=packet['result']
            prior=next(x['result'] for x in json.loads((self.output/'final/diagnostics.json').read_text(encoding='utf-8'))['images'] if x['image_id']=='A179.jpg')
            self.assertEqual(r['status'],prior['status'])
            self.assertEqual(compare(r['objects'],prior['objects']),[])
            self.assertEqual(r['counts'],prior['counts'])
            export_result(self.output/'worker_export','A179.jpg','final',r,counts,b.metadata)
            changed=b.rejudge(r,dict(counts,**{'1':2}))
            self.assertEqual(changed['status'],'FAIL')
            self.assertEqual(changed['objects'],r['objects'])
        finally:worker.close()

    def test_real_empty_background_and_fixed_order_constraints(self):
        import json
        from src.models.baseline1.features import load_image_bgr
        image=load_image_bgr('datasets/mechanical_components_v2/public/train/images/G01.jpg')
        records={}
        for model in ('baseline3','final'):
            r=self.backends[model].infer(image,dict.fromkeys('12345',0))
            validate_result(r,model,image.shape)
            self.assertNotEqual(r['status'],'ERROR')
            records[model]=dict(status=r['status'],counts=r['counts'],message=r['message'])
        for model in ('baseline1','baseline2'):
            b=self.backends[model]
            self.assertEqual(b.infer(image,dict.fromkeys('12345',0))['status'],'UNSUPPORTED_COUNTS')
            r=b.infer(image,reference_counts())
            validate_result(r,model,image.shape)
            self.assertIn(r['status'],('PASS','FAIL','REVIEW'))
        (self.output/'runtime_checks.json').write_text(json.dumps(dict(empty_background=records,camera='NOT_RUN'),indent=2))


if __name__=='__main__':unittest.main()

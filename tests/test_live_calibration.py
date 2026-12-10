import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from scripts.calibrate_live import fit_scale
from src import live_calibration as live


class LiveCalibrationTests(unittest.TestCase):
    def test_measured_scale_and_five_independent_checks(self):
        line=[[10,10],[110,10]]
        ppm,checks,consistency=fit_scale(line,[[10,10],[10,110]],50,50,[line]*5,50,.5)
        self.assertEqual(ppm,[2.,2.]);self.assertTrue(all(r['passed'] for r in checks))
        with self.assertRaisesRegex(ValueError,'checks failed'):
            fit_scale(line,[[10,10],[10,110]],50,50,[line]*5,40,.5)

    def test_independent_overlay_and_hash_guard_without_touching_original_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);background=root/'background.png'
            cv2.imencode('.png',np.full((20,30,3),200,np.uint8))[1].tofile(str(background))
            profile=dict(schema='p07-live-calibration/v1',fixed_setup_confirmed=True,check_passed=True,
                conditions='FIXTURE ONLY',checks=[{'passed':True}]*5,frame_size=[30,20],px_per_mm=[2.,2.],
                relative_scale_consistency=.01,calibration_id='FIXTURE',files_sha256={'background.png':live.digest(background)})
            path=root/'profile.json';path.write_text(json.dumps(profile))
            old={'frame_size':[3024,4032],'px_per_mm':[35.,35.]}
            native=SimpleNamespace(calibration=old,config={'foreground':{}},files=[],metadata={})
            native._signature=lambda:tuple((str(p),p.stat().st_size) for p in native.files)
            backend=SimpleNamespace(model='baseline3',native=native,metadata={})
            with patch.object(live,'ROOT',root),patch.object(live,'DevelopmentForeground',return_value=object()):
                wrapped=live.apply_profile(backend,'profile.json')
                self.assertEqual(old['frame_size'],[3024,4032])
                self.assertEqual(native.calibration['frame_size'],[30,20])
                self.assertEqual(wrapped.metadata['physical_acceptance'],'NOT_VERIFIED')
                background.write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):live.apply_profile(backend,'profile.json')

    def test_image_models_do_not_acquire_fake_calibration(self):
        backend=SimpleNamespace(model='baseline1',metadata={'calibration':None})
        self.assertIs(live.apply_profile(backend,'missing.json'),backend)
        self.assertIsNone(backend.metadata['calibration'])


if __name__=='__main__':unittest.main()

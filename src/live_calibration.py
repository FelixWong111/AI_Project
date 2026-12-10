"""Explicit runtime calibration overlay; frozen photo artifacts stay untouched."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from src.models.baseline3.size_candidate import DevelopmentForeground
from src.models.baseline1.features import load_image_bgr

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LiveBackend:
    is_mock = False

    def __init__(self, backend, profile, path):
        self.backend, self.native, self.metadata = backend, backend.native, backend.metadata
        self.profile, self.path = profile, path

    def synchronize(self):
        self.backend.synchronize()

    def annotate(self, result):
        result = deepcopy(result)
        if result.get('inspection'):
            result['inspection']['calibration'].update(calibration_id=self.profile['calibration_id'],
                validated=False, instructor_approved=False, live_profile=str(self.path),
                independent_ruler_check=self.profile['checks'])
        return result

    def infer(self, frame, expected):
        return self.annotate(self.backend.infer(frame, expected))

    def rejudge(self, result, expected):
        return self.annotate(self.backend.rejudge(result, expected))


def apply_profile(backend, filename):
    if backend.model not in ('baseline3', 'final'):
        return backend  # image-level models have no geometric calibration
    path = (ROOT / filename).resolve()
    profile = json.loads(path.read_text(encoding='utf-8'))
    if (profile.get('schema') != 'p07-live-calibration/v1' or
        profile.get('fixed_setup_confirmed') is not True or
        profile.get('check_passed') is not True or not profile.get('conditions')):
        raise ValueError('Live calibration needs fixed-setup confirmation and measured independent checks')
    scale = profile['px_per_mm']
    import math
    if len(scale)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in scale):
        raise ValueError('Invalid live px/mm')
    if len(profile.get('checks', [])) < 5 or any(not r['passed'] for r in profile['checks']):
        raise ValueError('Five independent work-area ruler checks are required')
    files=[path]
    for name, expected in profile['files_sha256'].items():
        artifact=(path.parent/name).resolve()
        if not artifact.is_relative_to(path.parent) or digest(artifact)!=expected:
            raise ValueError('Live calibration artifact SHA256 mismatch: '+name)
        files.append(artifact)
    background_path=path.parent/'background.png'
    background=load_image_bgr(str(background_path))
    if list(background.shape[1::-1])!=profile['frame_size']:
        raise ValueError('Live background dimensions disagree with calibration')
    target=backend.native.native if backend.model=='final' else backend.native
    target.calibration=dict(schema='runtime-ruler-scale/v1',frame_size=profile['frame_size'],
        px_per_mm=scale,relative_conservative_scale_envelope=profile['relative_scale_consistency'],
        capture_geometry_id=profile['calibration_id'],instructor_approved=False,
        independent_caliper_validation=False,conditions=profile['conditions'])
    foreground=deepcopy(target.config['foreground'])
    foreground.update(background_path=str(background_path),reference_id='background.png',
                      capture_geometry_id=profile['calibration_id'])
    target.foreground=DevelopmentForeground(background,foreground)
    # Append real files to the existing runtime-change guard; do not replace
    # any frozen selection/calibration file or relax its constructor checks.
    target.files.extend(files);target.signature=target._signature()
    if backend.model=='final':
        backend.native.files.extend(files);backend.native.signature=backend.native._signature()
    metadata=dict(calibration=deepcopy(target.calibration),live_calibration_id=profile['calibration_id'],
        live_profile=str(path),live_profile_sha256=digest(path),physical_acceptance='NOT_VERIFIED',
        calibration_scope='Five image-ruler checks; no caliper/height-parallax/manufacturing-tolerance approval')
    target.metadata.update(metadata);backend.native.metadata.update(metadata);backend.metadata.update(metadata)
    return LiveBackend(backend,profile,path)

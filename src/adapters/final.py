"""Production boundary around the unchanged, frozen H3 + P1 evidence functions.

No datasets, labels or research evaluation routines are read during inference.
Geometry is order-independent: recover evidence using the common reference
order, then apply the caller's order to those same observations.
"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from src.p07_bridge import validate_frame
from src.work_orders import reference_counts, validate_counts

ROOT = Path(__file__).resolve().parents[2]


def implementation():
    name = '_p07_frozen_h3p1'
    if name not in sys.modules:
        folder = ROOT / 'docs/stage3/reference_improved'
        sys.path.insert(0, str(folder.parent / 'unet/reserved90_comparison'))
        spec = importlib.util.spec_from_file_location(name, folder / 'run.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


class FinalBackend:
    is_mock = False

    def __init__(self, config=None):
        self.core = implementation()
        # Preserve the frozen hardware settings, using the canonical release weight.
        import cv2, torch
        from src.p07_bridge import load_backend
        from src.improvements.unet_system_ablation import SystemAblation
        cv2.setNumThreads(2);torch.set_num_threads(4)
        settings=self.core.load(self.core.SETTINGS)
        settings['checkpoint']=(config or {}).get('unet_checkpoint','models/release/final/best.pt')
        native=load_backend('real','baseline3',self.core.load(ROOT/'config/p07.json')).native
        self.study=SystemAblation(native,ROOT/settings['checkpoint'],settings)
        self.native = self.study.native
        self.cfg, self.h3 = self.core.load(self.core.QC), self.core.load(self.core.H3)
        self.files = list(self.native.files)
        self.metadata = deepcopy(self.native.metadata)
        self.metadata.update(model='final', model_id='final', model_version='H3+P1 / C seed123',
            business_decision_owner='baseline3_adapter', baseline3_mode='H3+P1',
            unet_device=str(self.study.device), output_capability='object_level',
            work_order_policy='Order-independent reference recovery; cached observation rejudgement',
            physical_acceptance='NOT_VERIFIED', score_type='none')
        checkpoint = ROOT / self.study.settings['checkpoint']
        self.metadata.update(unet_checkpoint=self.study.settings['checkpoint'],
            unet_sha256=self.core.sha(checkpoint),
            model_file_size_bytes=self.metadata['model_file_size_bytes']+checkpoint.stat().st_size)
        self.signature = self._signature()

    def _signature(self):
        return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in self.files)

    def synchronize(self):
        self.native.synchronize()
        import torch
        if self.study.device.type == 'cuda':
            torch.cuda.synchronize(self.study.device)

    def infer(self, frame, expected_counts):
        validate_frame(frame)
        expected = validate_counts(expected_counts)
        if self.signature != self._signature():
            raise RuntimeError('Final artifacts changed; reload model')
        reference = reference_counts()
        raw = self.native.detector.infer(frame, reference)
        a, b, ca, cb, events, eligible, times = self.core.session(
            self.study, frame, raw, reference, self.cfg, self.h3, check_cache=False)
        residual = cb.residual.astype(bool) if cb.residual is not None else None
        result, removed, semantic_ms = b, 0, 0.
        if residual is not None and residual.any() and eligible:
            start = perf_counter()
            exclusion = np.zeros_like(residual)
            for obj, masks in eligible:
                region = self.core.sites(residual.shape, frame.shape[:2], obj, raw['objects'], masks)
                if region is not None:
                    exclusion |= region[0]
            result, _, removed_pixels = self.core.judge(self.native, b, residual, exclusion,
                ca.components, self.native.foreground.config['parameters']['minimum_area'])
            removed = int(removed_pixels.sum())
            semantic_ms = (perf_counter()-start)*1000
        result = deepcopy(result)
        result['final_evidence'] = dict(h3_events=events, p1_removed_pixels=removed,
                                      p1_ms=semantic_ms, phases=times)
        return self.rejudge(result, expected)

    def rejudge(self, result, expected_counts):
        result = self.native.rejudge(result, validate_counts(expected_counts))
        result.update(model_id='final', model_version=self.metadata['model_version'],
                      baseline3_mode='H3+P1')
        return result


def create_backend(*, model_id, config):
    if model_id != 'final':
        raise ValueError('H3+P1 backend requires model_id=final')
    return FinalBackend(config)

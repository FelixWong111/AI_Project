"""Offline-only U-Net evidence hooks for the frozen Stage 2 decision path."""

from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from scripts.stage3.evaluate_geometry_oracle import LocalForeground, bind
from scripts.stage3.oracle_contours import measure
from scripts.stage3.unet.train import load_checkpoint
from scripts.stage3.unet.v002_evaluate import largest_outline, validate_provenance
from src.models.baseline3 import size_repaired as v2
from src.stage3.unet.dataset import Roi, normalized
from src.stage3.unet.model import masks_from_logits

BOX = ('xmin', 'ymin', 'xmax', 'ymax')
SCREWS = frozenset((1, 2, 3))
SEGMENTABLE = SCREWS | {5}
MODES = {
    'E0': (frozenset(), frozenset()),
    'E1': (SCREWS, frozenset()),
    'E2': (SEGMENTABLE, frozenset()),
    'E3': (frozenset(), SEGMENTABLE),
    'E4': (SEGMENTABLE, SEGMENTABLE),
}
PHASES = ('roi_crop', 'unet_forward', 'mask_postprocess', 'size_verification',
          'local_foreground', 'global_residual')


@dataclass
class Timing:
    seconds: dict = field(default_factory=lambda: dict.fromkeys(PHASES, 0.0))

    def call(self, phase, fn, *args, **kwargs):
        started = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.seconds[phase] += perf_counter() - started


@dataclass
class Evidence:
    roi: Roi
    outer_xy: np.ndarray | None = None
    metal: np.ndarray | None = None
    measurement: dict | None = None
    foreground_reason: str = ''
    size_reason: str = ''
    owned_fraction: float | None = None


def analyze_masks(roi, outer_mask, child_mask, obj, scale, settings, params, need_size):
    """Validate a connected, box-owned silhouette in original image pixels."""
    evidence = Evidence(roi)
    try:
        outer, _ = largest_outline(outer_mask)
        if outer.min(axis=0).min() == 0 or np.any(outer.max(axis=0) >= [roi.width-1, roi.height-1]):
            raise ValueError('OUTER_MASK_TOUCHES_CROP_EDGE')
        x1, y1, x2, y2 = (obj[key] for key in BOX)
        margin = settings['box_edge_allowance_px']
        origin = np.array([roi.left, roi.top])
        whole = outer + origin
        inside = ((whole >= [x1-margin, y1-margin]) & (whole <= [x2+margin, y2+margin])).all(axis=1)
        evidence.owned_fraction = float(inside.mean())
        if evidence.owned_fraction < settings['minimum_box_ownership']:
            raise ValueError('OUTER_CONTOUR_OUTSIDE_DETECTION')
        washer = obj['class_id'] == 5
        child = None
        if washer:
            child, _ = largest_outline(child_mask)
        metal = np.zeros_like(outer_mask)
        cv2.fillPoly(metal, [outer.astype(np.int32)], 1)
        if child is not None:
            # Keep all pixels predicted as apertures out of the metal evidence.
            metal &= (1-child_mask)
            if np.any(np.logical_and(child_mask, np.logical_not(outer_mask))):
                raise ValueError('APERTURE_OUTSIDE_WASHER')
        evidence.outer_xy = cv2.convexHull(whole.astype(np.int32))[:, 0]
        evidence.metal = metal
    except (ValueError, cv2.error) as exc:
        evidence.foreground_reason = evidence.size_reason = str(exc)
        return evidence

    if need_size:
        try:
            if child is None:
                child, _ = largest_outline(child_mask)
            m, _ = measure(outer, child, scale, washer, params)
            evidence.measurement = m
            if m['status'] != 'MEASURED_CANDIDATE':
                evidence.size_reason = 'UNET_CONTOUR_GEOMETRY_UNRELIABLE'
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            evidence.size_reason = str(exc)
    return evidence


class ForegroundTiming:
    """Measure the original light-fit and association inside v2 foreground."""

    def __init__(self, provider, timing):
        self.provider = provider
        self.timing = timing

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def process(self, frame, raw):
        return self.timing.call('local_foreground', self.provider.process, frame, raw)


def timed_foreground(fn, provider, frame, raw, supports, timing):
    before = timing.seconds['local_foreground']
    start = perf_counter()
    result = fn(ForegroundTiming(provider, timing), frame, raw, supports)
    timing.seconds['global_residual'] += perf_counter() - start - (timing.seconds['local_foreground'] - before)
    return result


def replace_measurement(baseline, evidence, obj):
    """Adapt ROI-local measurement lines to the frozen v2 ROI convention."""
    m = deepcopy(evidence.measurement)
    x1, y1, x2, y2 = (obj[key] for key in BOX)
    pad = max(24, round(max(x2-x1, y2-y1)*.35))
    origin = [max(0, int(x1)-pad), max(0, int(y1)-pad)]
    offset = np.subtract([evidence.roi.left, evidence.roi.top], origin)
    for dim in m['dimensions'].values():
        dim['line_xy'] = (np.asarray(dim['line_xy']) + offset).tolist()
    m['contours_xy'] = baseline['contours_xy'] if baseline['status'] == 'MEASURED_CANDIDATE' else []
    m['diagnostics']['segmentation_source'] = 'UNET_C_SEED123'
    m['diagnostics']['box_owned_contour_fraction'] = evidence.owned_fraction
    return m


class SystemAblation:
    def __init__(self, native, checkpoint, settings):
        self.native = native
        self.settings = settings
        self.device = torch.device(settings['device'])
        self.model, state = load_checkpoint(checkpoint, self.device)
        validate_provenance(state)
        self.config = state['config']
        if self.config['seed'] != 123 or self.config['encoder'] != 'resnet18':
            raise ValueError('Expected frozen pretrained C seed 123')
        self.model.eval()

    def reference(self, frame, raw, counts, timing):
        ids = iter(o['detection_id'] for o in raw['objects'] if o['class_id'] != 0)
        measurements = {}

        def measure_original(*args, **kwargs):
            m = timing.call('size_verification', v2.measure_object, *args, **kwargs)
            measurements[next(ids)] = deepcopy(m)
            return m

        def assess(*args):
            return timing.call('size_verification', v2.assess, *args)

        def foreground(provider, image, raw, supports):
            return timed_foreground(v2.foreground_conservation, provider, image, raw, supports, timing)

        process = bind(v2.RepairedSizeBackend.process_observations, measure_object=measure_original,
                       assess=assess, foreground_conservation=foreground)
        return process(self.native, frame, raw, counts), measurements

    def predict_masks(self, frame, objects, timing):
        def prepare():
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            rois = [Roi.from_box([o[k] for k in BOX], rgb.size, self.config['side'],
                                  self.config['padding']) for o in objects]
            inputs = torch.stack([normalized(roi.image(rgb)) for roi in rois]).to(self.device)
            torch.cuda.synchronize(self.device)
            return rois, inputs

        def forward(inputs):
            with torch.inference_mode():
                logits = self.model(inputs)
                torch.cuda.synchronize(self.device)
                return logits

        def postprocess(rois, logits):
            masks = masks_from_logits(logits, self.config['threshold']).cpu().numpy()
            outputs = []
            for roi, arr, obj in zip(rois, masks, objects):
                outer = 0 if obj['class_id'] == 5 else 2
                outputs.append((roi, roi.unletterbox(arr[outer]), roi.unletterbox(arr[outer+1])))
            return outputs

        rois, inputs = timing.call('roi_crop', prepare)
        logits = timing.call('unet_forward', forward, inputs)
        return timing.call('mask_postprocess', postprocess, rois, logits)

    def variant(self, mode, frame, raw, counts, reference, baseline, timing):
        sizes, foregrounds = MODES[mode]
        baseline_objects = {o['detection_id']: o for o in reference['objects']}
        locked = {i for i, o in baseline_objects.items() if o['class_id'] == 0}
        requested = [o for o in raw['objects'] if o['class_id'] in sizes | foregrounds
                     and o['detection_id'] not in locked]
        events, replacements, accepted = [], dict(baseline), {}
        original_foreground = reference['inspection']['foreground']
        compatible = reference['inspection']['calibration_compatible']
        masks = self.predict_masks(frame, requested, timing) if compatible and requested else [None]*len(requested)
        for obj, mask in zip(requested, masks):
            idx, cid = obj['detection_id'], obj['class_id']
            event = dict(detection_id=idx, detector_class_id=cid, box=[obj[k] for k in BOX])
            for key, families in (('size', sizes), ('foreground', foregrounds)):
                event[key] = 'FALLBACK' if cid in families else 'NOT_REQUESTED'
            if mask is None:
                events.append(dict(event, size_reason='CALIBRATION_FRAME_MISMATCH',
                                   foreground_reason='CALIBRATION_FRAME_MISMATCH'))
                continue
            family = '5' if cid == 5 else '1'
            params = self.native.selection['selected'][family]['parameters']
            e = timing.call('size_verification' if cid in sizes else 'local_foreground', analyze_masks,
                            *mask, obj, self.native.calibration['px_per_mm'], self.settings, params, cid in sizes)
            event.update(size_reason=e.size_reason, foreground_reason=e.foreground_reason,
                         owned_fraction=e.owned_fraction, proposed_measurement=e.measurement)
            if cid in sizes and not e.size_reason:
                replacements[idx] = timing.call('size_verification', replace_measurement, baseline[idx], e, obj)
                event['size'] = 'APPLIED'
            if cid in foregrounds and not e.foreground_reason:
                accepted[idx] = e
                event['foreground'] = 'APPLIED'
            events.append(event)

        def prepare_foreground():
            mask = np.zeros(frame.shape[:2], np.uint8)
            for e in accepted.values():
                roi = e.roi
                mask[roi.top:roi.top+roi.height, roi.left:roi.left+roi.width] |= e.metal
            return cv2.resize(mask, (self.native.foreground.width, self.native.foreground.height),
                              interpolation=cv2.INTER_NEAREST)

        def foreground(provider, image, raw, supports):
            if not accepted:
                return deepcopy(original_foreground)
            proxy = LocalForeground(timing.call('local_foreground', prepare_foreground))
            frozen = bind(v2.foreground_conservation, cv2=proxy)
            shapes = {**supports, **{idx: [e.outer_xy.tolist()] for idx, e in accepted.items()}}
            result = timed_foreground(frozen, provider, image, raw, shapes, timing)
            if proxy.calls == 0 or not result.get('background_usable', False):
                for event in events:
                    if event['foreground'] == 'APPLIED':
                        event.update(foreground='FALLBACK', foreground_reason='FROZEN_BACKGROUND_GUARD')
                return deepcopy(original_foreground)
            if proxy.calls != 2:
                raise RuntimeError('Frozen foreground hook did not reach the expected mask stage')
            return dict(result, unet_positive_local_pixels_added=proxy.added)

        def assess(*args):
            return timing.call('size_verification', v2.assess, *args)

        process = bind(v2.RepairedSizeBackend.process_observations, assess=assess,
                       foreground_conservation=foreground)
        result = process(self.native, frame, raw, counts, measurement_cache=replacements)
        restored = preserve_id0(self.native, result, baseline_objects, locked, counts)
        return restored, dict(locked_id0=sorted(locked), events=events)


def preserve_id0(native, result, baseline_objects, locked, counts):
    """Retain frozen rejections if changed support makes the reducer ambiguous."""
    restored = [obj['detection_id'] for obj in result['objects']
                if obj['detection_id'] in locked and obj['class_id'] != 0]
    if not restored:
        return result
    result['objects'] = [deepcopy(baseline_objects[obj['detection_id']]) if obj['detection_id'] in restored else obj
                         for obj in result['objects']]
    result['inspection']['failure_reasons'].extend(
        f'object {idx}: FROZEN_SIZE_ID0_RETAINED' for idx in restored)
    result['inspection']['protected_frozen_id0'] = restored
    return native.rejudge(result, counts)

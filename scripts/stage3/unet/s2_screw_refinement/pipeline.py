"""Experiment-only bindings that keep the v2 decision and foreground."""

from copy import deepcopy
from dataclasses import dataclass, replace

import cv2

from scripts.stage3.evaluate_geometry_oracle import bind
from scripts.stage3.unet.v002_evaluate import largest_outline
from src.improvements.unet_system_ablation import (
    SCREWS, SystemAblation, analyze_masks, preserve_id0, replace_measurement,
)
from src.models.baseline3 import size_repaired as v2

from .refinement import refine


@dataclass
class Screw:
    detection: dict
    masks: tuple
    direct: object
    frozen: dict

    def refined(self, frame, scale, settings):
        roi, outer, shaft = self.masks
        if self.direct.size_reason:
            failure = 'S2_SEED_' + self.direct.size_reason
            return (dict(status='UNMEASURABLE', dimensions={}, reason=failure,
                         diagnostics=dict(quality_valid_for_rejection=False)), {})
        gray = cv2.cvtColor(frame[roi.top:roi.top+roi.height, roi.left:roi.left+roi.width],
                            cv2.COLOR_BGR2GRAY)
        outer_contour, _ = largest_outline(outer)
        shaft_contour, _ = largest_outline(shaft)
        return refine(gray, roi, outer_contour, shaft_contour, self.direct.measurement, scale,
                      settings, self.frozen)


class ScrewStudy(SystemAblation):
    def subjects(self, frame, detections, baseline, timing):
        scale = self.native.calibration['px_per_mm']
        params = self.native.selection['selected']['1']['parameters']
        masks = self.predict_masks(frame, detections, timing) if detections else []
        return [Screw(obj, mask, timing.call('size_verification', analyze_masks,
                    *mask, obj, scale, self.settings, params, True), baseline.get(obj['detection_id'], {}))
                for obj, mask in zip(detections, masks, strict=True)]

    def variant_s2(self, frame, raw, counts, reference, baseline, timing, settings):
        if not settings['enabled'] or not reference['inspection']['calibration_compatible']:
            return reference, {'events': [], 'disabled_or_incompatible': True}
        reference_objects = {o['detection_id']: o for o in reference['objects']}
        locked = {i for i, o in reference_objects.items() if o['class_id'] == 0}
        selected = [o for o in raw['objects'] if o['class_id'] in SCREWS and o['detection_id'] not in locked]
        cache, events = dict(baseline), []
        for subject in self.subjects(frame, selected, baseline, timing):
            idx = subject.detection['detection_id']
            refined, trace = timing.call('size_verification', subject.refined, frame,
                                        self.native.calibration['px_per_mm'], settings)
            # Keep only the old geometry's foreground contour when using an
            # S2 dimension. The separate frozen foreground is also reused.
            lab = replace(subject.direct, measurement=refined)
            if refined['status'] == 'MEASURED_CANDIDATE':
                cache[idx] = replace_measurement(baseline[idx], lab, subject.detection)
                cache[idx]['diagnostics']['segmentation_source'] = 'S2_RAW_EDGE_UNET_C_SEED123'
            else:
                cache[idx] = dict(refined, contours_xy=[])
            events.append(dict(detection_id=idx, detector_class_id=subject.detection['class_id'],
                               size='APPLIED' if not refined['reason'] else 'UNMEASURABLE',
                               foreground='NOT_REQUESTED', status=refined['status'], reason=refined['reason'],
                               direct=subject.direct.measurement, refined=refined, trace=trace))

        def foreground(*_):
            return deepcopy(reference['inspection']['foreground'])

        def assess(*args):
            return timing.call('size_verification', v2.assess, *args)

        replay = bind(v2.RepairedSizeBackend.process_observations, foreground_conservation=foreground, assess=assess)
        result = replay(self.native, frame, raw, counts, measurement_cache=cache)
        return preserve_id0(self.native, result, reference_objects, locked, counts), dict(events=events)

"""Washer-only empirical bands and transparent three-state decision policies."""
import numpy as np

from src.models.baseline3.size_repaired import assess

DIMENSIONS = ('outer_diameter', 'inner_diameter')
POLICIES = ('A_outer', 'B_inner', 'C_strict_consensus', 'D_assisted_rejection',
            'E_joint_projection', 'E_weighted_distance')
OLD_STATUS = {'WITHIN_DEVELOPMENT_BAND': 'PASS', 'OUTSIDE_DEVELOPMENT_BAND': 'FAIL'}


def measure(row, offsets=None):
    if row['measurement_quality'] != 'MEASURED_CANDIDATE':
        return None
    if offsets is None:
        return np.array([row['C0_outer'], row['C0_inner']], float)
    return np.array([row['C5_raw_outer'], row['C0_inner']], float) + offsets


def uncertainty(row, values):
    return np.maximum(row['local_uncertainty_mm'],
                      values * [row['outer_ellipse_rms_fraction'], row['inner_ellipse_rms_fraction']])


def old_decision(row, values, bands, specs):
    if values is None:
        return 'REVIEW', row['measurement_reason'], {}
    evidence = dict(status='MEASURED_CANDIDATE',
                    dimensions={key:{'mm_estimate':float(value)} for key,value in zip(DIMENSIONS,values)},
                    diagnostics={key:row[key] for key in
                        ('outer_ellipse_rms_fraction','inner_ellipse_rms_fraction')} |
                        {'measurement_uncertainty_mm':row['local_uncertainty_mm'],
                         'quality_valid_for_rejection':True})
    conclusion, details, limits = assess(evidence, 5, bands, specs)
    return OLD_STATUS.get(conclusion, 'REVIEW'), conclusion, dict(dimensions=details, uncertainty=limits)


def fit_offsets(rows, nominal):
    legal = [r for r in rows if r['truth_id']=='5' and r['annotation_quality']=='ACCEPTED_POLYGON'
             and r['measurement_quality']=='MEASURED_CANDIDATE' and r['roi_route']=='FROZEN_YOLO']
    assert len({r['scene_component'] for r in legal}) >= 2
    specimens = {r['specimen_id'] for r in legal}
    # Match the previous W1-D-minor / W2-B estimator: one median per specimen.
    biases = [[np.array(nominal)-measure(r,[0,0]) for r in legal if r['specimen_id']==key]
              for key in sorted(specimens)]
    return np.median([np.median(samples,axis=0) for samples in biases],axis=0).tolist()


def dispersion_group(rows, offsets, truth):
    groups = sorted({r['scene_component'] for r in rows if r['truth_id']==truth})
    return np.array([np.median([measure(r,offsets) for r in rows
                              if r['truth_id']==truth and r['scene_component']==group], axis=0)
                     for group in groups])


def band(legal, wrong, resolution, *, nonnegative=False):
    """Robust legal envelope, gap midpoint if separated, overlap buffer otherwise."""
    center = np.median(legal)
    radius = max(3 * 1.4826 * np.median(np.abs(legal-center)), 3 * resolution)
    lo, hi = center-radius, center+radius
    pl, ph = np.percentile(legal,[5,95])
    nl, nh = np.percentile(wrong,[5,95])
    if nh < pl and (pl-nh) >= resolution:
        lo = max(lo, (pl+nh)/2)
    elif ph < nl and (nl-ph) >= resolution:
        hi = min(hi, (ph+nl)/2)
    lo = max(0.,lo) if nonnegative else lo
    assert lo < hi
    return dict(low=float(lo),high=float(hi),legal_p05=float(pl),legal_p95=float(ph),
                wrong_p05=float(nl),wrong_p95=float(nh),
                wrong_support=[float(nl-resolution),float(nh+resolution)], nonnegative=nonnegative)


def fit_rules(rows, offsets):
    quality = [r for r in rows if r['roi_route']=='FROZEN_YOLO' and measure(r,offsets) is not None]
    legal, wrong = (dispersion_group(quality,offsets,c) for c in ('5','0'))
    assert min(len(legal),len(wrong)) >= 3
    resolutions = np.median([uncertainty(r,measure(r,offsets)) for r in quality],axis=0)
    center = np.median(legal,axis=0)
    deviation = np.maximum(1.4826*np.median(np.abs(legal-center),axis=0),resolutions)
    a,b = ((m-center)/deviation for m in (legal,wrong))
    direction = np.median(a,axis=0)-np.median(b,axis=0)
    direction /= np.linalg.norm(direction)
    resol = resolutions/deviation
    return dict(outer=band(legal[:,0], wrong[:,0], resolutions[0],nonnegative=True),
                inner=band(legal[:,1], wrong[:,1], resolutions[1],nonnegative=True),
                joint=band(a@direction,b@direction,resol@np.abs(direction)),
                distance=band(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1),
                              np.linalg.norm(resol),nonnegative=True),
                center=center.tolist(),deviation=deviation.tolist(),direction=direction.tolist(),
                legal_components=len(legal),wrong_components=len(wrong))


def score(value, margin, limits):
    lower, upper = value-margin, value+margin
    if limits['nonnegative']:
        lower = max(0.,lower)
    if upper < limits['low'] or lower > limits['high']:
        return 'FAIL', 'OUTSIDE_LEGAL_ENVELOPE'
    if lower < limits['low'] or upper > limits['high']:
        return 'REVIEW', 'ACCEPTANCE_EDGE'
    a,b = limits['wrong_support']
    if lower <= b and upper >= a:
        return 'REVIEW', 'ID0_DISTRIBUTION_OVERLAP'
    return 'PASS', 'WITHIN_LEGAL_ENVELOPE'


def decide(policy, row, values, rules):
    if values is None:
        return 'REVIEW', row['measurement_reason'], {}
    margins = uncertainty(row, values)
    individual = [score(v,u,rules[k]) for v,u,k in zip(values,margins,('outer','inner'))]
    trace = dict(zip(('outer','inner'),individual))
    trace['local_uncertainty_mm'] = margins.tolist()
    axis = ('A_outer','B_inner')
    if policy in axis:
        label, reason = individual[axis.index(policy)]
    elif policy.startswith(('C_', 'D_')):
        labels = {s[0] for s in individual}
        if labels == {'PASS'}:
            label, reason = 'PASS', 'BOTH_DIMENSIONS_SUPPORT_ID5'
        elif labels == {'FAIL'} or (policy.startswith('D_') and 'FAIL' in labels):
            label, reason = 'FAIL', 'DIMENSION_OUTSIDE_WITH_MARGIN'
        else:
            label, reason = 'REVIEW', 'BORDERLINE_OR_CONFLICTING_DIMENSIONS'
    elif policy in POLICIES[-2:]:
        normalized = (values-rules['center'])/rules['deviation']
        errors = margins/rules['deviation']
        if policy == 'E_joint_projection':
            direction = np.array(rules['direction'])
            value, margin, key = normalized@direction, errors@np.abs(direction), 'joint'
        else:
            value, margin, key = np.linalg.norm(normalized), np.linalg.norm(errors), 'distance'
        label, reason = score(value,margin,rules[key])
        trace.update(joint_score=float(value), joint_margin=float(margin))
    else:
        raise ValueError(policy)
    return label, reason, trace

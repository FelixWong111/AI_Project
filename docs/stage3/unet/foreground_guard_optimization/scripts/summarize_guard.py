"""Combine the manual inspection of rendered pixels with measured replay evidence."""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_guard_experiment import HERE, MODES, load, read_csv, save, sha, write_csv

# Inspect overlays/*/regions_zoom.png in original/Mask/residual order.
# Categories describe the dominant visible origin, and may coexist in one image.
VISUAL = {
    'A067.jpg':('B','Residual 8 follows the aperture rim. Residuals 4, 14, 17 lie on textured metal.'),
    'A088.jpg':('B','Residual 5 traces the aperture rim. Residual 1 occupies the annular face and 11 follows the outer lower edge.'),
    'A091.jpg':('B','Residuals 3, 4, 6 follow aperture arcs. The other highlighted pieces follow the textured or bright metal face.'),
    'A136.jpg':('A','Residuals 1, 5, 13 follow the bright outer side or nearby transition into the grey background.'),
    'A164.jpg':('A','Residual 15 is a narrow strip along the lower outer edge with visible dark halo.'),
    'A165.jpg':('A','Residual 11 is a short lower rim and adjacent contrast strip.'),
    'A207.jpg':('A','Residuals 1, 2, 4 follow the overexposed washer face and the bordering aperture or outer rim.'),
    'A208.jpg':('A','Residuals 1, 3, 5, 15 follow the bright washer face and the bordering inner/outer edges.'),
    'H018.jpg':('D','Residual 1 connects the washer and a nearby screw already detected by YOLO. The washer Mask cannot own the screw-side residual.'),
}


def main(run_id):
    out=HERE/'results'/run_id/'val80'
    cases=load(out/'case_evidence.json')
    scores=read_csv(out/'per_image_scored.csv')
    decision={(r['image_id'],r['variant']):r for r in scores}
    assert len(cases)==len(VISUAL)==9
    audit, masks, residuals, components=[],[],[],[]
    for item in cases:
        name=item['image_id']
        category,visual=VISUAL[name]
        x=item['explanation']
        assessable=x is not None
        total=x['total_pixels'] if assessable else None
        explained=x['explained_pixels'] if assessable else None
        c5=item['c5'] or {}
        row = dict(image_id=name,visual_class=category,visual_evidence=visual,original=item['status'],
                   truth=decision[name,'F0']['truth'],foreground_reason=item['foreground'],
                   review_reasons=' | '.join(item['reasons']),mask_quality=item['mask_quality'],
                   outer_mm=c5.get('outer_diameter'),inner_mm=c5.get('inner_diameter'),c5_gate=item['c5_status'],
                   potential_false_block='VISIBLE_WASHER_ARTIFACT' if category in ('A','B') else 'UNRESOLVED_PEER')
        audit.append(row|{m:decision[name,m]['final'] for m in MODES})
        masks.append(dict(image_id=name,mask_quality=item['mask_quality'],**item['quality_features']))
        residuals.append(dict(image_id=name,total_raw_residual_px=total,covered_raw_residual_px=explained,
            explained_fraction=explained/total if total else None,
            protected_or_outside_box_px=x['outside_box_px'] if assessable else None,
            aperture_residual_px=x['hole_residual_px'] if assessable else None,
            retained_original_components='|'.join(map(str,x['retained_original_components'])) if assessable else None,
            local_clearance=x['clear'] if assessable else None,
            gate_applied_F2=decision[name,'F2']['decision_reason'],gate_applied_F3=decision[name,'F3']['decision_reason']))
        if assessable:
            components.extend(dict(image_id=name,**r) for r in x['regions'])
    write_csv(out/'val80_case_audit.csv',audit)
    write_csv(out/'mask_quality.csv',masks)
    write_csv(out/'residual_explanation.csv',residuals)
    write_csv(out/'region_components.csv',components)
    totals=[r for r in residuals if r['total_raw_residual_px'] is not None]
    save(out/'diagnosis_summary.json',dict(visual_cases=dict(Counter(r['visual_class'] for r in audit)),
         confirmed_extra_part_visual_cases=0, mask_quality_pass=sum(r['mask_quality']=='PASS' for r in audit),
         total_px=sum(r['total_raw_residual_px'] for r in totals),
         explained_px=sum(r['covered_raw_residual_px'] for r in totals),
         any_clear=sum(r['local_clearance'] for r in totals)))
    plots=HERE/'plots'
    plots.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,4.2),layout='constrained')
    names=[r['image_id'] for r in totals]
    explained=np.array([r['covered_raw_residual_px'] for r in totals])
    remaining=np.array([r['total_raw_residual_px'] for r in totals])-explained
    ax.bar(names,explained,label='Covered by strict metal evidence',color='#377960')
    ax.bar(names,remaining,bottom=explained,label='Remaining original foreground',color='#b95042')
    ax.set(ylabel='Residual pixels on 756 × 1008 grid',title='Retrospective Val80 washer REVIEW cases')
    ax.legend()
    fig.savefig(plots/'residual_explanation.png',dpi=145)
    plt.close(fig)
    with (out/'visual_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv
        w=csv.writer(f)
        w.writerow(['image_id','role','path','sha256'])
        for item in cases:
            name=item['image_id']
            w.writerow([name,'original_source',item['source'],item['image_sha256']])
            for p in sorted((HERE/'overlays'/Path(name).stem).glob('*.png')):
                w.writerow([name,p.stem,p.relative_to(HERE).as_posix(),sha(p)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    main(parser.parse_args().run_id)

"""Build nominal-reference evidence from frozen size and segmentation results."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import os
import shutil

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from measure_seeds import OUT,ROOT,INTERVAL,RUNS
from scripts.stage3.evaluate_geometry_oracle import load,read_csv,save,sha
from scripts.stage3.unet.evaluate_system_ablation import VAL,protect
from src.evaluator import iou
from src.improvements.unet_system_ablation import BOX
from src.stage3.unet.dataset import Roi

DEV,REG='development','retained_scene_validation'
L,D='underhead_length','thread_major_diameter'
O,I='outer_diameter','inner_diameter'
VAL_RUN=ROOT/'results/stage3/unet_system_ablation/20261206T033045Z-948d8bd8'
SPECIAL=ROOT/'datasets/mechanical_components_v2/size_special/manifest.csv'
DATASET=ROOT/'data/stage3/unet/dataset_v002'
LABELS={'01':'ID3','02':'ID1','03':'ID0-C','04':'ID4','05':'ID0-B','06':'ID2','07':'ID5','08':'ID0-A'}


def csv_out(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def spec_table():
    specs={x['class_id']:x for x in load(ROOT/'config/p06_part_specs_candidate.json')['items']}
    result={}
    core=[('ID1','M4×25',{D:4,L:25}),('ID2','M5×10',{D:5,L:10}),('ID3','M4×10',{D:4,L:10}),
          ('ID4','M4',{ 'across_flats':7,'thickness':3.1}),('ID5','5×15×1.2',{I:5,O:15,'thickness':1.2}),
          ('ID0-A','M6',{'nominal_thread':6,'across_flats_approx':10,'height_approx':11.7}),
          ('ID0-B','4×8×0.5',{I:4,O:8,'thickness':.5}),('ID0-C','M4×40',{D:4,'supplier_thread_length':40})]
    for label,name,dims in core:
        item=specs.get(int(label[2]),{}) if len(label)==3 else {}
        result[label]=dict(label=label,designation=name,reference_mm=dims,
            length_definition=('Supplier under-head field in P06 extract; verify drawing endpoints' if L in dims else
            '40 mm supplier threaded length; head-under start equivalence unverified' if label=='ID0-C' else 'N/A'),
            product=item.get('product_name_zh',{'ID0-A':'316盖型螺母','ID0-B':'304小平垫圈','ID0-C':'304十字螺钉'}.get(label)),
            source='User supplier specification attachment' + (' plus config/p06_part_specs_candidate.json' if item else ''),
            manufacturing_tolerance='NOT_AVAILABLE',supplier_image_sha256=item.get('source_image_sha256'),
            specimen_link=('FAMILY_ONLY_SKU_UNCONFIRMED' if label=='ID0-B' else 'NOMINAL_RECORD_NOT_CALIPER'),
            unet_scope='NO_NUT_CHANNELS' if label in ('ID4','ID0-A') else 'PLANAR_LENGTH_OR_DIAMETERS_ONLY')
    return result


def available(m,d):
    return m.get('status')=='MEASURED_CANDIDATE' and d in m.get('dimensions',{})


def signed_stats(a):
    return dict(n=len(a),bias=float(np.mean(a)) if len(a) else None,median=float(np.median(a)) if len(a) else None,
        sd=float(np.std(a,ddof=1)) if len(a)>1 else None,
        **{name:float(fn(np.abs(a))) if len(a) else None for name,fn in
           [('mae',np.mean),('rmse',lambda e: np.sqrt(np.mean(e**2))),
            ('p90_abs',lambda e: np.percentile(e,90)),('p95_abs',lambda e: np.percentile(e,95))]})


def mapped_data(sources):
    instances=load(DATASET/'accepted/instances.json')
    split={r['instance_id']:s for s in ('train','val') for r in read_csv(DATASET/f'splits/split_v002/{s}.csv')}
    assert len(split)==len(instances)==147
    by_filename={r['image_id']:r for r in sources}
    assert len(by_filename)==220
    mapped=[]
    for r in instances:
        sid=r.get('physical_object_id','UNKNOWN')
        linked=by_filename.get(r['image_id'])
        known=bool(linked and linked['specimen']==sid and
                   linked['truth_id']==r['class_id'] and
                   (ROOT/linked['image_path']).resolve()==(ROOT/r['original_image_path']).resolve())
        mapped.append(dict(dataset='dataset_v002',split=split[r['instance_id']],image_id=r['image_id'],
            image_path=r['original_image_path'],image_sha256=r['source_sha256'],instance_id=r['instance_id'],
            scene=r['scene_group'],class_id=r['class_id'],specimen=sid,
            label=LABELS[sid[-2:]] if known else 'UNKNOWN',
            mapping_status='SPECIMEN_MANIFEST' if known else 'UNVERIFIED_SPECIMEN',
            cache_image=linked['image_id'] if known else None))
    truth=defaultdict(list)
    for g in read_csv(VAL/'ground_truth_objects.csv'):
        truth[g['image_id']].append(g)
    reference={r['image_id']:r['result'] for r in load(VAL_RUN/'E2/predictions/diagnostics.json')['images']}
    val_metrics=[]
    val_sha={}
    for scene in load(VAL_RUN/'frozen_yolo.json'):
        n=scene['image_id']
        path=(VAL/'images'/n).resolve()
        assert path.parent==VAL/'images'
        val_sha[n]=sha(path)
        det=scene['objects']; gold=truth[n]
        associations={}
        if det and gold:
            matrix=np.array([[iou([d[k] for k in BOX],[float(g[k]) for k in BOX]) for g in gold] for d in det])
            rr,cc=linear_sum_assignment(-np.where(matrix>=.5,matrix,0))
            associations={int(j):det[i] for i,j in zip(rr,cc) if matrix[i,j]>=.5}
        for j,g in enumerate(gold):
            d=associations.get(j)
            instance=dict(dataset='public_Val80',split='validation',image_id=n,image_path=path.relative_to(ROOT).as_posix(),
                image_sha256=val_sha[n],instance_id=f"{n}#{g['object_id']}",scene=n,class_id=int(g['class_id']),
                specimen='UNKNOWN',label='UNKNOWN',mapping_status='CLASS_KNOWN_SPECIMEN_UNVERIFIED',cache_image=n if d else None)
            mapped.append(instance)
            if d:
                o=next(x for x in reference[n]['objects'] if x['detection_id']==d['detection_id'])
                m=o['size_evidence'].get('measurement',{})
                if m.get('diagnostics',{}).get('segmentation_source')=='UNET_C_SEED123':
                    for k,v in m['dimensions'].items():
                        val_metrics.append(dict(instance,method='U-Net C',seed=123,dimension=k,measurement_status=m['status'],
                            status='UNKNOWN_SPEC',pixels=v['pixels'],projection_mm=v['mm_estimate'],scale_px_mm=35.7584464442507,
                            reason='Public Val class label only; no specimen-specific nominal error'))
    return mapped,val_metrics,val_sha


def special_records(data,extra,specs,exif,scale):
    rows=[]
    for r in data:
        label=LABELS[r['specimen'][-2:]]
        dimensions=(L,D) if r['family'] in (1,2,3) else (O,I) if r['family']==5 else ('across_flats',)
        methods=[('v2',None,r['methods']['v2']),('U-Net C',123,r['methods']['unet'])]
        if r['split']==DEV and r['family']!=4:
            methods.extend(('U-Net C',seed,extra[seed][r['image_id']]) for seed in (42,3407))
        e=exif.get(r['image_id'],{})
        for method,seed,m in methods:
            line=m.get('dimensions',{}).get(L,{}).get('line_xy')
            angle=None
            if line is not None:
                x,y=np.subtract(*line)
                a=abs(float(np.degrees(np.arctan2(y,x))))%180
                angle=min(a,180-a)
            view='UNKNOWN' if angle is None else 'near_horizontal' if angle<=30 else 'near_vertical' if angle>=60 else 'diagonal'
            for dim in dimensions:
                d=m.get('dimensions',{}).get(dim,{})
                nominal=specs[label]['reference_mm'].get(dim)
                estimate=d.get('mm_estimate')
                state=m['status']
                paired=available(m,dim) and nominal is not None
                err=estimate-nominal if paired else None
                caveat='FAMILY_LINK_UNVERIFIED' if label=='ID0-B' else 'AXIAL_DEFINITION_UNVERIFIED' if label=='ID0-C' and dim==L else 'SUPPLIER_NOMINAL_PROJECTION'
                rows.append(dict(dataset='size_special',split=r['split'],image_id=r['image_id'],
                    image_path=r['image_path'],scene=r['scene_id'],instance_id=r['image_id']+'#single',
                    specimen=r['specimen'],label=label,class_id=r['truth_id'],raw_yolo_id=r['raw_class_id'],
                    yolo_route=r['roi_route'],method=method,seed=seed,dimension=dim,measurement_status=state,
                    status='UNKNOWN_SPEC' if nominal is None else 'LOW_CONFIDENCE' if paired else 'NOT_MEASURABLE',
                    comparison_scope=caveat,nominal_mm=nominal,pixels=d.get('pixels'),projection_mm=estimate,
                    signed_error_mm=err,absolute_error_mm=abs(err) if paired else None,
                    relative_error_pct=100*err/nominal if paired else None,reason=m.get('reason',''),
                    scale_px_mm=scale,calibration='FROZEN_RULER_PROJECTION_ONLY',
                    view_bin=view,in_plane_angle_deg=angle,digital_zoom=e.get('digital_zoom'),exif_orientation=e.get('orientation')))
    return rows


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['split'],r['label'],r['method'],r['seed'],r['dimension'],r['comparison_scope'])].append(r)
    output=[]
    for (split,label,method,seed,dim,scope),rs in groups.items():
        errs=[r['signed_error_mm'] for r in rs if r['signed_error_mm'] is not None]
        output.append(dict(split=split,label=label,method=method,seed=seed,dimension=dim,scope=scope,
            attempts=len(rs),measured=sum(r['measurement_status']=='MEASURED_CANDIDATE' for r in rs),
            excluded_error=len(rs)-len(errs),**signed_stats(errs)))
    return output


def paired_methods(rows):
    groups=defaultdict(dict)
    for r in rows:
        if r['seed'] in (None,123) and r['label'] in ('ID1','ID2','ID3','ID5'):
            groups[(r['label'],r['split'],r['dimension'],r['image_id'])][r['method']]=r
    result=[]
    for split in (DEV,REG,'combined_descriptive'):
        for dim in (L,D,O,I):
            for label in ('ALL','ID1','ID2','ID3','ID5'):
                picks=[g for (c,s,k,_),g in groups.items() if k==dim and (c==label or label=='ALL')
                       and (s==split or split=='combined_descriptive')]
                if not picks:
                    continue
                both=[g for g in picks if all(g[m]['signed_error_mm'] is not None for m in ('v2','U-Net C'))]
                for m in ('v2','U-Net C'):
                    a=[g[m]['signed_error_mm'] for g in both]
                    count=sum(g[m]['measurement_status']=='MEASURED_CANDIDATE' for g in picks)
                    result.append(dict(split=split,label=label,dimension=dim,method=m,total=len(picks),
                        measured=count,failed=len(picks)-count,coverage=count/len(picks),**signed_stats(a)))
    return result


def seed_stability(rows):
    grouped=defaultdict(dict)
    for r in rows:
        if r['split']==DEV and r['method']=='U-Net C' and r['dimension'] in (L,D,O,I):
            grouped[(r['label'],r['dimension'],r['image_id'])][r['seed']]=r
    result=[]
    for label,dim in sorted({(a,b) for a,b,_ in grouped}):
        scope=[v for (a,b,_),v in grouped.items() if (a,b)==(label,dim)]
        common=[v for v in scope if all(v[s]['measurement_status']=='MEASURED_CANDIDATE' and
                                        v[s]['projection_mm'] is not None for s in (42,123,3407))]
        for seed in (42,123,3407):
            delta=[v[seed]['projection_mm']-v[123]['projection_mm'] for v in common]
            err=[v[seed]['signed_error_mm'] for v in common if v[seed]['signed_error_mm'] is not None]
            result.append(dict(label=label,dimension=dim,seed=seed,total=len(scope),common_measured=len(common),
                measured=sum(v[seed]['measurement_status']=='MEASURED_CANDIDATE' for v in scope),
                mean_difference_from_c123_mm=float(np.mean(delta)) if delta else None,
                mean_abs_difference_from_c123_mm=float(np.mean(np.abs(delta))) if delta else None,
                **signed_stats(err)))
    return result


def repeatability(data):
    groups=defaultdict(list)
    for r in data:
        if r['seed']==123 and r['signed_error_mm'] is not None:
            for v in ('all',r['view_bin']):
                groups[(r['split'],r['specimen'],r['dimension'],v)].append(r)
    result=[]
    for (s,p,d,v),rs in groups.items():
        zo=[(r['digital_zoom'],r['signed_error_mm']) for r in rs if r['digital_zoom'] is not None]
        corr=None
        if len(zo)>=5 and np.ptp([x[0] for x in zo])>1e-8 and np.ptp([x[1] for x in zo])>1e-8:
            corr=float(np.corrcoef(np.asarray(zo).T)[0,1])
        result.append(dict(split=s,specimen=p,dimension=d,view=v,zoom_n=len(zo),zoom_error_correlation=corr,
                           **signed_stats([r['signed_error_mm'] for r in rs])))
    return result


def separability(rows):
    samples=defaultdict(list)
    for r in rows:
        if r['seed']==123 and r['measurement_status']=='MEASURED_CANDIDATE' and r['projection_mm'] is not None:
            samples[(r['split'],r['label'],r['dimension'])].append(r['projection_mm'])
    pairs=[('ID1','ID3',(L,D)),('ID2','ID3',(L,D)),('ID1','ID2',(L,D)),
           ('ID0-C','ID1',(L,D)),('ID0-C','ID2',(L,D)),('ID0-C','ID3',(L,D)),('ID5','ID0-B',(I,O))]
    out=[]
    for s in (DEV,REG):
        for a,b,keys in pairs:
            for d in keys:
                x,y=samples[(s,a,d)],samples[(s,b,d)]
                gap=max(min(x),min(y))-min(max(x),max(y)) if x and y else None
                out.append(dict(scope=s,label_a=a,label_b=b,dimension=d,a_n=len(x),b_n=len(y),
                    a_min=min(x,default=None),a_max=max(x,default=None),
                    b_min=min(y,default=None),b_max=max(y,default=None),
                    observed_gap_mm=gap,interpretation='DISJOINT_OBSERVED' if gap is not None and gap>0 else 'OVERLAP',
                    new_interval_false_reject='NOT_AVAILABLE',new_interval_false_accept='NOT_AVAILABLE'))
    return out


def system_rows():
    interval=load(INTERVAL/'summary.json')
    old=interval['val80']['cached']
    s2=load(ROOT/'outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598/summary.json')
    result=[]
    sets=[('A','T0 E2',old['E2'],None),('B','NOT_FIT',None,None),
          ('C','frozen v2 E0',old['E0'],None),('D','S2 mask + raw edge',s2['modes']['S2'],s2['quality']['S2']),
          ('D_aux','E4 mask dimensions + mask foreground',old['E4'],None)]
    target={v['method']:[r for r in interval['verdicts']
                         if r['split']==REG and r['specimen'][-2:] not in ('04','08') and r['method']==v['method']]
            for v in interval['verdicts']}
    for name,variant,summary,quality in sets:
        m=summary['metrics'] if summary else {}
        tp=m.get('passed',{}).get('recall_all_eligible','NOT_AVAILABLE')
        regime={'A':'T0','C':'v2'}.get(name)
        reg=target.get(regime,[])
        legal=[r for r in reg if r['truth_id']]
        wrong=[r for r in reg if not r['truth_id']]
        result.append(dict(scope='system_comparison',scheme=name,variant=variant,
            val_accuracy=m.get('all_input_correct_fraction','NOT_AVAILABLE'),
            val_accept_true_pass=tp,val_false_pass=m.get('false_pass',{}).get('count','NOT_AVAILABLE'),
            val_false_fail=m.get('false_fail',{}).get('count','NOT_AVAILABLE'),
            val_review=m.get('status_counts',{}).get('REVIEW','NOT_AVAILABLE'),
            val_id0_object_recall=summary['id0']['recall'] if summary else 'NOT_AVAILABLE',
            retained_legal_accept_count=sum(r['accepted'] for r in legal) if legal else 'NOT_AVAILABLE',
            retained_legal_n=sum(r['n'] for r in legal) if legal else 'NOT_AVAILABLE',
            retained_wrong_reject_count=sum(r['rejected'] for r in wrong) if wrong else 'NOT_AVAILABLE',
            retained_wrong_n=sum(r['n'] for r in wrong) if wrong else 'NOT_AVAILABLE',
            retained_wrong_accept_count=sum(r['accepted'] for r in wrong) if wrong else 'NOT_AVAILABLE',
            retained_measurement_coverage=sum(r['measured'] for r in reg)/sum(r['n'] for r in reg) if reg else 'NOT_AVAILABLE',
            val_screw_measurement_coverage=quality['measured']/quality['eligible'] if quality else 'NOT_AVAILABLE',
            offline_median_ms=summary['latency']['total_ms']['median_ms'] if summary else 'NOT_AVAILABLE',
            offline_p95_ms=summary['latency']['total_ms']['p95_ms'] if summary else 'NOT_AVAILABLE',
            calibration_error='SEE_PAIRED_NOMINAL_CSV' if name in ('A','C') else 'NOT_AVAILABLE',
            camera_end_to_end='NOT_AVAILABLE',independent_specimen_test='NOT_AVAILABLE'))
    return result


def plots(out,rows,specs):
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    for d in ('histograms','boxplots','size_space'):
        (out/d).mkdir(exist_ok=True)
    good=[r for r in rows if r['measurement_status']=='MEASURED_CANDIDATE']
    development=[r for r in good if r['split']==DEV]
    for label in ('ID1','ID2','ID3','ID5','ID0-B','ID0-C'):
        dims=(I,O) if label in ('ID5','ID0-B') else (L,D)
        fig,ax=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
        for d,a in zip(dims,ax):
            series=[[r['projection_mm'] for r in development if r['label']==label and r['dimension']==d
                     and (r['method'],r['seed'])==method] for method in [('v2',None),('U-Net C',123)]]
            edges=np.histogram_bin_edges(series[0]+series[1],bins=8)
            for z,name,color in zip(series,['Frozen v2','C seed 123'],['#397ca1','#d86833']):
                if z:
                    a.hist(z,bins=edges,histtype='step',lw=2,label=name,color=color)
            nom=specs[label]['reference_mm'].get(d)
            if nom is not None:
                a.axvline(nom,color='#303030',ls='--',label='Supplier nominal')
            a.set(xlabel=d+' (projected mm)',ylabel='Views')
            a.legend(fontsize=8)
        fig.suptitle(label+' · size development')
        fig.savefig(out/'histograms'/f'{label}.png',dpi=125)
        plt.close(fig)
    for d in (L,D,O,I):
        labels=[]; data=[]
        for label in ('ID1','ID2','ID3','ID5','ID0-B','ID0-C'):
            for method,seed in [('v2',None),('U-Net C',42),('U-Net C',123),('U-Net C',3407)]:
                values=[r['projection_mm'] for r in development if r['label']==label and r['dimension']==d
                        and (r['method'],r['seed'])==(method,seed)]
                if values:
                    labels.append(f'{label} {seed or "v2"}')
                    data.append(values)
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        ax.boxplot(data,tick_labels=labels)
        ax.tick_params(axis='x',rotation=30)
        ax.set(ylabel='Projected mm',title=d+' · same-specimen repeated development views')
        fig.savefig(out/'boxplots'/f'{d}.png',dpi=125)
        plt.close(fig)
    frozen=load(ROOT/'models/release/baseline3/selection.json')['bands']
    for name,dims,classes,legals in [('screws',(L,D),('ID1','ID2','ID3','ID0-C'),(1,2,3)),
                                    ('washers',(O,I),('ID5','ID0-B'),(5,))]:
        values=defaultdict(dict)
        for r in good:
            if r['seed']==123 and r['label'] in classes and r['dimension'] in dims:
                values[(r['split'],r['label'],r['image_id'])][r['dimension']]=r['projection_mm']
        fig,axes=plt.subplots(1,2,figsize=(11,4),sharex=True,sharey=True,layout='constrained')
        for split,a in zip((DEV,REG),axes):
            for cid in legals:
                b=[frozen[str(cid)][key] for key in dims]
                lo=[x['min_mm'] for x in b]
                a.add_patch(Rectangle(lo,*[x['max_mm']-l for x,l in zip(b,lo)],alpha=.10,color='#44905b'))
            for label in classes:
                pairs=[tuple(g[d] for d in dims) for (s,c,_),g in values.items()
                       if s==split and c==label and all(d in g for d in dims)]
                if pairs:
                    a.scatter(*zip(*pairs),label=label,s=18)
            a.set(xlabel=dims[0]+' (projected mm)',ylabel=dims[1]+' (projected mm)',title=split)
            a.autoscale_view()
            a.legend()
        fig.savefig(out/'size_space'/f'{name}.png',dpi=125)
        plt.close(fig)


def overlays(out,sources):
    o=out/'overlays'
    o.mkdir(exist_ok=True)
    first=ROOT/'outputs/stage3/unet/s2_screw_refinement/validation-20261206T035902Z-178fb598'
    for path,name in [(first/'refined_diagnostics/A048_det0/measurement_overlay.png','A048_length_failure.png'),
        (VAL_RUN/'E03_g5/original_pixel_overlay.png','E03_length_and_diameter_failure.png')]:
        shutil.copyfile(path,o/name)
    origin=[]
    from src.models.baseline1.features import load_image_bgr
    for suffix,caption in [('07','ID5 accepted washer'),('05','ID0-B family, SKU link unverified')]:
        eligible=[r for r in sources if r['split']==DEV and r['specimen'].endswith(suffix)
                  and r['roi_route']=='FROZEN_YOLO' and available(r['methods']['unet'],O)]
        center=np.median([r['methods']['unet']['dimensions'][O]['mm_estimate'] for r in eligible])
        r=min(eligible,key=lambda q:abs(q['methods']['unet']['dimensions'][O]['mm_estimate']-center))
        full=load_image_bgr(str(ROOT/r['image_path']))
        roi=Roi.from_box(r['box'],full.shape[1::-1],192,.18)
        image=full[roi.top:roi.top+roi.height,roi.left:roi.left+roi.width].copy()
        m=r['methods']['unet']['dimensions']
        for k,color in [(O,(20,155,250)),(I,(65,200,110))]:
            a,b=np.rint(m[k]['line_xy']).astype(int)
            cv2.line(image,tuple(a),tuple(b),color,3,cv2.LINE_AA)
            for pt in (a,b):
                cv2.circle(image,tuple(pt),5,color,-1)
        image=cv2.copyMakeBorder(image,58,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
        cv2.putText(image,caption,(12,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1,cv2.LINE_AA)
        cv2.putText(image,f"Outer {m[O]['mm_estimate']:.2f}  Inner {m[I]['mm_estimate']:.2f} projected mm",
                    (12,42),cv2.FONT_HERSHEY_SIMPLEX,.50,(0,0,0),1,cv2.LINE_AA)
        name=f'{suffix}_{Path(r["image_id"]).stem}.png'
        ok,buf=cv2.imencode('.png',image)
        assert ok
        buf.tofile(str(o/name))
        origin.append(dict(image=r['image_id'],overlay=name,source=r['image_path'],method='C seed123'))
    csv_out(o/'source_manifest.csv',origin)


def main(run):
    meta=load(run/'provenance.json')
    assert all(sha(ROOT/p)==h for p,h in meta['frozen_assets'].items())
    assert all(sha(INTERVAL/(s+'.json'))==h for s,h in meta['old_measurements'].items())
    if (run/'spec_manifest.csv').exists():
        raise FileExistsError('Existing nominal-validation tables are preserved')
    specs=spec_table()
    save(run/'specifications.json',specs)
    csv_out(run/'spec_manifest.csv',[dict(row,dimension=d,nominal_mm=v)
            for row in specs.values() for d,v in row['reference_mm'].items()])
    sources=load(INTERVAL/'development.json')+load(INTERVAL/'retained_scene_validation.json')
    extra={seed:load(run/f'seed_{seed}_development.json') for seed in (42,3407)}
    exif={r['image_id']:r for r in load(ROOT/'results/baseline3_v2_experiment/size_development_v1/capture_exif_audit.json')}
    rows=special_records(sources,extra,specs,exif,meta['scale_px_per_mm'][0])
    mapped,val_rows,val_sha=mapped_data(sources)
    roi_rows=[]
    for seed in (42,123,3407):
        path=RUNS/f'v002_comparison/evaluations/C_{seed}/predicted_box_geometry.json'
        data=load(path)
        ids={r['instance_id']:r for r in mapped if r['dataset']=='dataset_v002'}
        for r in data:
            for d in ((O,I) if 'washer' in r['family'] else (L,D)):
                m=r['prediction_geometry']
                roi_rows.append(dict(ids[r['instance_id']],method='U-Net C',seed=seed,dimension=d,
                    status='UNKNOWN_SPEC',measurement_status=m['status'],pixels=m['dimensions'].get(d),
                    projection_mm=None,signed_error_mm=None,reason=m.get('reason','')))
    manifest={r['image_id']:r for r in read_csv(SPECIAL)}
    assert len({r['derived_sha256'] for r in manifest.values()})==220
    all_hashes={r['derived_sha256'] for r in manifest.values()}
    u_hashes={r['image_sha256'] for r in mapped if r['dataset']=='dataset_v002'}
    overlap=dict(special_unique_images=len(all_hashes),exact_image_overlap_v002_special=len(u_hashes & all_hashes),
        exact_image_overlap_v002_val80=len(u_hashes & set(val_sha.values())),
        exact_image_overlap_special_val80=len(all_hashes & set(val_sha.values())),
        shared_special_specimens=sorted({r['specimen'] for r in sources if r['split']==DEV}&{r['specimen'] for r in sources if r['split']==REG}),
        mapped_v002=Counter(r['split'] for r in mapped if r['dataset']=='dataset_v002' and r['label']!='UNKNOWN'),
        public_val_target_instances=sum(r['dataset']=='public_Val80' for r in mapped))
    csv_out(run/'instance_specimen_mapping.csv',mapped)
    csv_out(run/'unknown_mapping.csv',[r for r in mapped if r['label']=='UNKNOWN']+
        [dict(dataset='size_special',split=r['split'],image_id=r['image_id'],image_path=r['image_path'],
              specimen=r['specimen'],label='ID0-B',mapping_status='FAMILY_ONLY_SKU_UNCONFIRMED') for r in sources if r['specimen'].endswith('05')])
    csv_out(run/'instance_measurements.csv',rows+roi_rows+val_rows)
    csv_out(run/'measurement_error_summary.csv',summarize(rows))
    csv_out(run/'seed_stability.csv',seed_stability(rows))
    csv_out(run/'method_comparison.csv',paired_methods(rows))
    csv_out(run/'view_repeatability.csv',repeatability(rows))
    csv_out(run/'classification_feasibility.csv',separability(rows)+system_rows())
    save(run/'overlap_audit.json',overlap)
    plots(run,rows,specs)
    overlays(run,sources)
    print(overlap,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    a=parser.parse_args()
    assert a.run_id.isascii() and a.run_id.replace('-','').isalnum()
    main(OUT/a.run_id)

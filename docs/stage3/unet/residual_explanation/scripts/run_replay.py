"""Single frozen Val80 replay with A/B/C and the four D ablations."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from residual import (HERE, ROOT, BOX, MODES, REGIONS, build_regions, describe, explain,
                      photometry, update_verdict)
from development_gate import H3, hardware, load, protect, read_csv, save, sha, table
from inner_hole import Roi, binary, check_features, normalized, rasterize, shape_features
from scripts.stage3.evaluate_geometry_oracle import bind
from scripts.stage3.unet.evaluate_system_ablation import ORDERS, VAL, validate_pair
from src.improvements.unet_system_ablation import Timing
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import validate_result
from src.stage3.unet.metrics import measure_mask
from src.work_orders import load_cases, reference_counts
from recovery import execute, targets
import compare_abc as previous
import replay as calibrated

SOURCE=H3/'val80'
QC=HERE.parent/'quality_gate_calibration/results/calibrated-20261206/freeze.json'
SCOPES=('A','B','C','D0','D1','D2','D3')


class ForegroundCache:
    """Reuse only the deterministic light fit and initial component association."""
    def __init__(self,provider,frame,raw,prior):
        self.provider=provider
        self.frame=frame
        self.raw=raw
        self.record=prior

    def __getattr__(self,key):
        return getattr(self.provider,key)

    def process(self,frame,raw):
        assert frame is self.frame and raw is self.raw
        if self.record is None:
            self.record=self.provider.process(frame,raw)
        return self.record


class Native:
    def __init__(self,native,frame,raw,prior=None):
        self.native=native
        self.foreground=ForegroundCache(native.foreground,frame,raw,prior)

    def __getattr__(self,key):
        return getattr(self.native,key)


class Masks:
    """One pixel conversion per eligible frame and one forward per supported size."""
    def __init__(self,study,frame,objects):
        self.study=study
        self.rows={}
        self.stats={}
        self.high=False
        if not objects:
            return
        start=perf_counter()
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        self.shared_ms=(perf_counter()-start)*1000
        for obj in objects:
            i=obj['detection_id']
            low=Roi.from_box([obj[k] for k in BOX],frame.shape[1::-1],192,study.config['padding'])
            crop=rgb[low.top:low.top+low.height,low.left:low.left+low.width]
            sides=(192,256) if obj['class_id']==5 else (192,)
            try:
                for s in sides:
                    roi=low if s==192 else Roi.from_box([obj[k] for k in BOX],frame.shape[1::-1],s,study.config['padding'])
                    assert (roi.left,roi.top,roi.width,roi.height)==(low.left,low.top,low.width,low.height)
                    begin=perf_counter()
                    padded=np.full((s,s,3),114,np.uint8)
                    padded[roi.content]=cv2.resize(crop,(roi.dw,roi.dh),interpolation=cv2.INTER_AREA)
                    tensor=normalized(padded)[None].to(study.device)
                    torch.cuda.synchronize(study.device)
                    before=perf_counter()
                    with torch.inference_mode():
                        logits=study.model(tensor).sigmoid()
                    torch.cuda.synchronize(study.device)
                    forward=(perf_counter()-before)*1000
                    post=perf_counter()
                    p=logits[0,0:2 if obj['class_id']==5 else 4].cpu().numpy()
                    if obj['class_id']!=5:
                        p=p[2:]
                    outer,hole=binary(roi,p)
                    self.rows[i,s]=(roi,outer,hole)
                    post=(perf_counter()-post)*1000
                    self.stats[i,s]=(forward,post,max(0.,(perf_counter()-begin)*1000-forward-post))
            except (ValueError,RuntimeError,cv2.error):
                self.rows.pop((i,192),None)
                self.rows.pop((i,256),None)

    def __getattr__(self,key):
        return getattr(self.study,key)

    def predict_masks(self,image,objects,timing):
        rows=[]
        for obj in objects:
            i=obj['detection_id']
            if (i,192) not in self.rows:
                raise RuntimeError('Cached U-Net evidence unavailable')
            roi,o,h=self.rows[i,192]
            if self.high and obj['class_id']==5:
                if (i,256) not in self.rows:
                    raise RuntimeError('Cached 256 hole unavailable')
                h=self.rows[i,256][2] & o
            rows.append((roi,o,h))
        return rows

    def elapsed(self,high):
        if not self.stats:
            return dict(outer192_ms=0.,hole256_ms=0.,mask_postprocess_ms=0.,roi_ms=0.)
        low=[v for k,v in self.stats.items() if k[1]==192]
        top=[v for k,v in self.stats.items() if k[1]==256 and high]
        return dict(outer192_ms=sum(x[0] for x in low),hole256_ms=sum(x[0] for x in top),
                    mask_postprocess_ms=sum(x[1] for x in low+top),roi_ms=self.shared_ms+sum(x[2] for x in low+top))


def variant(masks,study,frame,raw,counts,base,baseline,capture,cfg,hole_config,high,new):
    recorded={}

    def track(*args,**kwargs):
        start=perf_counter()
        result=execute(*args,**kwargs)
        recorded.update(args=args,kwargs=kwargs,wall_ms=(perf_counter()-start)*1000)
        return result

    def revised(roi,o,h,obj,peers,limits,values):
        if obj['class_id']!=5:
            return calibrated.quality_gate(roi,o,h,obj,peers,limits,values)
        reason,features=shape_features(frame,roi,o,h,obj,peers,limits)
        values.update(features)
        return reason or check_features(features,limits['child_fraction'],hole_config['inner_gate'])

    runner=bind(previous.run_variant,execute=track)
    call=bind(calibrated.calibrated_variant,previous=SimpleNamespace(run_variant=runner),
              quality_gate=revised if new else calibrated.quality_gate)
    masks.high=high
    result=call(masks,frame,raw,counts,base,baseline,capture,'B',cfg)
    total=result[-1]|masks.elapsed(high)
    total['auxiliary_ms']+=sum(masks.elapsed(high).values())
    return (*result[:-1],total),recorded


def print_image(path,data):
    ok,buff=cv2.imencode(path.suffix,data)
    assert ok
    buff.tofile(str(path))


def inspect_case(folder,path,frame,provider,a,b,original,refined,raw,target,mask,profile,variants):
    folder.mkdir(parents=True)
    copyfile(path,folder/'original_rgb.jpg')
    photo=photometry(provider,frame,refined['inspection']['foreground'])
    regions=build_regions(b.mask.shape,frame.shape[:2],target,raw['objects'],mask)
    hsv=np.array([[40,190,80],[20,190,220],[200,100,80],[230,125,40],
                  [150,125,160],[180,70,180],[75,55,240]],np.uint8)
    canvas=cv2.resize(frame,b.mask.shape[::-1],interpolation=cv2.INTER_AREA)
    all_rows=[]
    for stem,capture in [('frozen_v2',a),('original',b)]:
        rows,classes=describe(capture.residual,regions,photo,profile['band_px'],capture.components)
        board=canvas.copy()
        residual=capture.residual.astype(bool)
        board[residual]=(.40*board[residual]+.60*hsv[classes[residual]]).astype(np.uint8)
        for row in rows:
            if row['area']<30:
                continue
            x,y,w,h=(row[k] for k in ('x','y','width','height'))
            cv2.rectangle(board,(x,y),(x+w,y+h),(235,235,235),1)
            cv2.putText(board,str(row['component']),(x,y-3),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1)
        for row in rows:
            all_rows.append(dict(image_id=path.name,residual_stage=stem,**row))
        print_image(folder/(stem+'_residual_overlay.jpg'),board)
        print_image(folder/(stem+'_residual_mask.png'),capture.residual*255)
        encoded=np.where(residual,classes+1,0).astype(np.uint8)
        print_image(folder/(stem+'_region_codes.png'),encoded)
    for name,arr in [('G01_background',provider.gray.astype(np.uint8)),('g01_absdiff',np.abs(photo[1]).astype(np.uint8)),
                     ('frozen_foreground_mask',a.mask*255),('unet_outer',regions.outer.astype(np.uint8)*255),
                     ('unet_hole',regions.hole.astype(np.uint8)*255),('unet_metal',regions.metal.astype(np.uint8)*255)]:
        print_image(folder/(name+'.png'),arr)
    r_records=[]
    for mode in MODES:
        x,y,rule=variants[mode]
        r_records.append(dict(image_id=path.name,mode=mode,pixels_original=int(b.residual.sum()),
                              explained=int(x.sum()),remaining=int(y.sum())))
        print_image(folder/(mode+'_explained_residual_mask.png'),x.astype(np.uint8)*255)
        print_image(folder/(mode+'_unexplained_residual_mask.png'),y.astype(np.uint8)*255)
        print_image(folder/(mode+'_explanation_rule_ids.png'),rule)
        overlay=canvas.copy()
        overlay[x]=(.38*overlay[x]+.62*np.array([55,215,60])).astype(np.uint8)
        overlay[y]=(.38*overlay[y]+.62*np.array([45,50,245])).astype(np.uint8)
        print_image(folder/(mode+'_partition_overlay.jpg'),overlay)
    save(folder/'provenance.json',dict(original_sha256=sha(path),original_source=path.relative_to(ROOT).as_posix(),
        selected_detection=target,codes={str(i+1):k for i,k in enumerate(REGIONS)},
        explanation_rule_ids={'1':'trusted metal','2':'outer boundary with photometric evidence','3':'qualified component core'},
        original_review=original['inspection']['decision_review_reasons'],
        refined_review=refined['inspection']['decision_review_reasons']))
    return all_rows,r_records


def annotate_masks(frame,path,raw,cache,output):
    from residual import plane,box_plane
    washer=next(o for o in raw['objects'] if o['class_id']==5)
    screw=next(o for o in raw['objects'] if o['detection_id']==0)
    masks=[]
    for obj in (washer,screw):
        r,a,b=cache.rows[obj['detection_id'],192]
        masks.append(plane(a,r,frame.shape[:2],frame.shape[:2]))
    a,b=masks
    shape=a.shape
    r1,r2=(box_plane(o,shape,shape,True) for o in (washer,screw))
    raw_overlap=a&b
    clipped=(a&r1,b&r2)
    ambiguous=clipped[0]&clipped[1]
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,45,125)>0
    # Show supported observed edges without assigning the overlap to either
    # object. This diagnostic is never used to change H018's business status.
    seam=edges&ambiguous
    exclusive=(clipped[0]&~ambiguous,clipped[1]&~ambiguous)
    res=(756,1008)
    panels=[]
    for m,n,u in [(a,b,raw_overlap),(*clipped,ambiguous),(*exclusive,ambiguous),(*exclusive,seam)]:
        image=cv2.resize(frame,res,interpolation=cv2.INTER_AREA)
        for f,color in [(m,[45,205,65]),(n,[235,165,55]),(u,[180,52,220])]:
            bit=cv2.resize(f.astype(np.uint8),res,interpolation=cv2.INTER_NEAREST)!=0
            image[bit]=(.5*image[bit]+.5*np.array(color)).astype(np.uint8)
        panels.append(cv2.resize(image,(378,504),interpolation=cv2.INTER_AREA))
    output.mkdir()
    for label,img in zip(('raw','box_clipped','class_exclusive_abstention','observed_edges'),panels,strict=True):
        print_image(output/(label+'.jpg'),img)
    save(output/'ownership.json',dict(image=path.name,raw_overlap=int(raw_overlap.sum()),
        box_clipped_overlap=int(ambiguous.sum()),ambiguous_left_unassigned=int(ambiguous.sum()),
        observed_edge_pixels_in_overlap=int(seam.sum()),status='REVIEW',separation_confirmed=False))


def ablation_masks(path,frame,raw,cache,folder):
    oracle=ROOT/'geometry_oracle_15JSON'/path.with_suffix('.json').name
    d=load(oracle)
    assert d['imageWidth']==frame.shape[1] and d['imageHeight']==frame.shape[0] and Path(d['imagePath']).name==path.name
    ann={o['label']:o['points'] for o in d['shapes'] if o['label'] in ('washer_outer','washer_inner')
         and o['shape_type']=='polygon'}
    if len(ann)!=2:
        return []
    obj=next(o for o in raw['objects'] if o['class_id']==5)
    i=obj['detection_id']
    low,outer,inner=cache.rows[i,192]
    truth=rasterize({'family':'legal_washer','polygons':ann},low)[1]
    rows=[]
    for side,tag in [(192,'D0_D1'),(256,'D2_D3')]:
        pred=cache.rows[i,side][2]&outer
        score=measure_mask(pred,truth)
        rows.append(dict(image_id=path.name,scheme=tag,resolution=side,**score))
    return rows


def finalize(base):
    """Score saved rows without another model pass."""
    val=base/'val80'
    frozen=load(base/'freeze.json')
    from scripts.stage3.unet.evaluate_system_ablation import SETTINGS
    assert protect(ROOT/load(SETTINGS)['checkpoint'])==frozen['protected']
    scores_input=read_csv(val/'latency.csv')
    assert len(scores_input)==80*len(SCOPES)
    for row in scores_input:
        row['attempts']=int(row['attempts'])
        row['processing_ms']=float(row['processing_ms'])
        row['foreground_rerun_ms']=float(row.get('foreground_rerun_ms') or 0.)
    scores=bind(previous.scoring,MODES=SCOPES,write_csv=table)(val,scores_input,{
        r['image_id']:r['result'] for r in load(previous.PRIOR/'E0/predictions/diagnostics.json')['images']})
    save(val/'receipt.json',dict(freeze_sha256=sha(base/'freeze.json'),val_fitting=False,protected_match=True,
        device=torch.cuda.get_device_name(),protected_files=len(frozen['protected']),
        cached_original_foreground_parity='EXACT',scored_modes=list(SCOPES)))
    print(scores,flush=True)


def run(run_id):
    base=HERE/'results'/run_id
    frozen=load(base/'freeze.json')
    assert all(sha(ROOT/p)==digest for p,digest in frozen['sources'].items())
    h3=load(H3/'freeze.json')
    cfg=load(QC)
    assert h3['selected']=='H3' and h3['parameters']['H3']==['hi',.5,False]
    study,checkpoint=hardware()
    assert protect(checkpoint)==frozen['protected']
    n=study.native
    history={(r['image_id'],r['variant']):r for r in read_csv(SOURCE/'per_image_results.csv')}
    old_d0={r['image_id']:r for r in read_csv(QC.parent/'val80/per_image_results.csv') if r['variant']=='B'}
    snapshots={r['image_id']:r['objects'] for r in load(previous.PRIOR/'frozen_yolo.json')}
    previous_fg={(r['image_id'],r['variant']):r for r in read_csv(SOURCE/'foreground_residuals.csv')}
    prior_trace={(r['image_id'],r['variant']):r for r in load(SOURCE/'evidence_trace.json')}
    focus={r['image_id'] for r in read_csv(SOURCE/'hole_stage_trace.csv') if r['variant']=='C'
           and r['status']=='REVIEW' and r['selection']=='C5_ORIGINAL_BANDS'}
    published_nine={r['image_id'] for r in read_csv(SOURCE/'nine_image_sources.csv')}
    val=base/'val80'
    val.mkdir(exist_ok=False)
    for name in ('A001.jpg','A002.jpg'):
        frame=load_image_bgr(str(previous.TRAIN/name))
        raw=n.detector.infer(frame,reference_counts())
        Masks(study,frame,[next(o for o in raw['objects'] if o['class_id']==5)])
        execute(n,frame,raw,reference_counts())
    timings,tracks,components,pixels,quality=[],[],[],[],[]
    for idx,case in enumerate(load_cases(ORDERS),1):
        name,counts=case['image_id'],case['expected_counts']
        path=(VAL/'images'/name).resolve()
        assert path.parent==(VAL/'images').resolve()
        frame=load_image_bgr(str(path))
        n.detector.synchronize()
        phase=perf_counter()
        raw=n.detector.infer(frame,counts)
        n.detector.synchronize()
        yolo=(perf_counter()-phase)*1000
        for x,y in zip(raw['objects'],snapshots[name],strict=True):
            assert (x['detection_id'],x['class_id'])==(y['detection_id'],y['class_id'])
            assert all(abs(x[k]-y[k])<=1e-5 for k in (*BOX,'score'))
        phase=perf_counter()
        native=Native(n,frame,raw)
        original,a,legacy,base_times=execute(native,frame,raw,counts)
        baseline_ms=(perf_counter()-phase)*1000
        assert history[name,'A']['final']==original['status']
        assert int(previous_fg[name,'A']['residual_pixels'])==int(a.residual.sum())
        requested=targets(raw,original,legacy,'B')
        cache=Masks(study,frame,requested)
        outcomes={}
        saved=None
        for mode,(high,new) in [('D0',(False,False)),('D1',(False,True)),('D2',(True,False)),('D3',(True,True))]:
            outcomes[mode],record=variant(cache,study,frame,raw,counts,original,legacy,a,cfg,h3,high,new)
            if mode=='D3':
                saved=record
        bresult,b,events,chosen,ref_times=outcomes['D3']
        assert outcomes['D0'][0]['status']==old_d0[name]['final']
        assert bresult['status']==history[name,'C']['final']
        assert np.array_equal(a.mask,b.mask)
        assert int(b.residual.sum())==int(previous_fg[name,'C']['residual_pixels'])
        assert bresult['inspection']['decision_review_reasons']==prior_trace[name,'C']['decision_review_reasons']
        outcomes['A']=(original,a,[],{},dict.fromkeys(previous.PHASES,0.))
        outcomes['B']=outcomes['D3']
        cresult=bresult
        cresidual=b.residual.astype(bool)
        ctimes=ref_times|dict(cached_foreground_ms=0.,partition_ms=0.,explanation_ms=0.)
        explanation_n=0
        if saved:
            phase=perf_counter()
            cached_native=Native(n,frame,raw,native.foreground.record)
            cached_result,c,_,t=execute(cached_native,*saved['args'][1:],**saved['kwargs'])
            optimized_ms=(perf_counter()-phase)*1000
            assert cached_result==bresult
            assert np.array_equal(c.mask,b.mask) and np.array_equal(c.residual,b.residual)
            ctimes['cached_foreground_ms']=t['original_foreground_ms']
            ctimes['auxiliary_ms']+=optimized_ms-saved['wall_ms']
            if bresult['status']=='REVIEW':
                wasm=[e for e in events if e.get('selection')=='C5_ORIGINAL_BANDS']
                if len(wasm)==1:
                    target=next(o for o in raw['objects'] if o['detection_id']==wasm[0]['detection_id'])
                    mask=chosen[target['detection_id']][0]
                    start=perf_counter()
                    r=build_regions(c.mask.shape,frame.shape[:2],target,raw['objects'],mask)
                    photo=photometry(n.foreground,frame,bresult['inspection']['foreground'])
                    ctimes['partition_ms']=(perf_counter()-start)*1000
                    start=perf_counter()
                    operational=frozen['operational']
                    exp,cresidual,rules=explain(operational,b.residual,a.components,r,photo,frozen['profile'])
                    explanation_n=int(exp.sum())
                    if explanation_n:
                        cresult=update_verdict(n,bresult,cresidual,a.components,frozen['profile']['component_min_area'])
                    ctimes['explanation_ms']=(perf_counter()-start)*1000
                    ctimes['auxiliary_ms']+=ctimes['partition_ms']+ctimes['explanation_ms']
                    if name in focus:
                        modes={m:explain(m,b.residual,a.components,r,photo,frozen['profile']) for m in MODES}
                        rows,variants=inspect_case(base/'diagnostics'/path.stem,path,frame,n.foreground,a,b,
                            original,bresult,raw,target,mask,frozen['profile'],modes)
                        components.extend(rows)
                        pixels.extend(variants)
        outcomes['C']=(cresult,b,events,chosen,ctimes)
        if name in published_nine:
            quality.extend(ablation_masks(path,frame,raw,cache,base))
        if name=='H018.jpg':
            annotate_masks(frame,path,raw,cache,base/'H018')
        for mode in SCOPES:
            result,current,data,_,time=outcomes[mode]
            validate_result(result,'baseline3',frame.shape)
            validate_pair(raw,original,result,counts)
            assert result['counts']==original['counts'] and (original['status']=='REVIEW' or result['status']==original['status'])
            assert bresult['status']!='PASS' or mode!='C' or result['status']=='PASS'
            chosen_events=[x for x in data if x.get('class_id')==5]
            taken=sum(e.get('selection')=='C5_ORIGINAL_BANDS' for e in chosen_events)
            common=dict(image_id=name,variant=mode,original=original['status'],final=result['status'],
                        attempts=len(data),washer_attempts=len(chosen_events),
                        hole_gate_pass=sum(not e.get('shape_gate','').startswith('GATE:') for e in chosen_events),
                        takeover=taken,foreground_clear=result['inspection']['foreground']['counts_complete'],
                        residual_remaining=int(cresidual.sum()) if mode=='C' else int(current.residual.sum()),
                        residual_explained=explanation_n if mode=='C' else 0)
            timings.append(common|dict(yolo_ms=yolo,**base_times,**time,processing_ms=yolo+baseline_ms+time['auxiliary_ms']))
            tracks.append(common|dict(events=data,reasons=result['inspection']['decision_review_reasons'],
                                      foreground_reason=result['inspection']['foreground']['reason']))
        if idx%10==0:
            print(f'Val80 {idx}/80',flush=True)
    assert len({r['image_id'] for r in components})==len(focus)==4
    table(val/'latency.csv',timings)
    table(val/'residual_components.csv',components)
    table(val/'four_residual_variants.csv',pixels)
    table(val/'ablation_hole_masks.csv',quality)
    save(val/'trace.json',tracks)
    finalize(base)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--score-only',action='store_true')
    args=parser.parse_args()
    assert args.run_id.isascii() and args.run_id.replace('-','').isalnum()
    if args.score_only:
        finalize(HERE/'results'/args.run_id)
    else:
        run(args.run_id)

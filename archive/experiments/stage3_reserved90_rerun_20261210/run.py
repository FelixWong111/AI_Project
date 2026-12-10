"""Replay pinned candidates and evaluate the selected pair with a shared detector."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import os
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent/'unet/reserved90_comparison')]
from audit import BASE, DATA, GT, H3, HISTORY, QC, REFERENCE, RELEASE, SEALED, SETTINGS, git, key, load, read_csv, save, sha, verify_files, write_csv
from compare import hardware, load_image_bgr, measure, prediction, read_trace, reserved_images, warm
from compare import candidates, session, validate_pair, validate_result
from score import assignment
from experiment import bind, variant
from recovery import execute, targets
from run_replay import Masks, Native
from semantic import judge, sites

import numpy as np
import psutil
import torch

from src.work_orders import load_cases

PUBLIC = DATA/'public'
STAGE2 = ROOT/'results/p08_stage2_final/baseline3/predictions'
LABELS = {'A':'Frozen Baseline3 v2','B':'H3','C':'H3 + P1','D':'H3 + P2','E':'H3 + P3','Q':'Quality-calibrated 192px fallback'}
CLASSES = list('012345')
STATUS = ('PASS','FAIL','REVIEW','ERROR')


def unique(rows):
    index = {r['image_id']:r for r in rows}
    assert len(rows)==len(index)
    return index


def ratio(n, d):
    return n/d if d else None


def stats(rows, imgs, objects, scheme, scope):
    result, obj, counts, cases = Counter(), {k:Counter() for k in CLASSES}, Counter(), []
    for r in rows:
        name=r['image_id']
        truth=imgs[name]['ground_truth_label']
        p=r['outcomes'][scheme]
        status=p['final']
        result[truth,status]+=1
        gt=objects.get(name,[])
        assert all(o['ignore']=='0' for o in gt)
        actual=Counter(o['class_id'] for o in gt)
        count=Counter(str(o['class_id']) for o in p['objects'])
        assert all(count[k]==p['observed_counts'][k] for k in CLASSES)
        exact=all(count[k]==actual[k] for k in '12345')
        counts['exact']+=exact
        mapping=assignment(p['objects'],gt)
        located0=sum(t in mapping and mapping[t][0]['class_id']==0 for t,o in enumerate(gt) if o['class_id']=='0')
        counts['located0']+=located0
        counts['rejected0']+=located0*(status=='FAIL')
        counts['pass0']+=bool(actual['0'] and status=='PASS')
        counts['review0']+=bool(actual['0'] and status=='REVIEW')
        counts['fail0']+=bool(actual['0'] and status=='FAIL')
        for k in CLASSES:
            a=[o for o in gt if o['class_id']==k]
            b=[o for o in p['objects'] if str(o['class_id'])==k]
            matched=assignment(b,a)
            n=len(matched)
            obj[k].update(tp=n,fp=len(b)-n,fn=len(a)-n,support=len(a),iou=sum(v[1] for v in matched.values()))
            counts[k]+=abs(count[k]-actual[k])
        cases.append(dict(dataset=scope,scheme=scheme,image_id=name,scene_id=imgs[name]['scene_id'],condition=imgs[name]['condition'],
                          ground_truth=truth,status=status,expected_counts=REFERENCE,gt_counts=dict(actual),observed_counts=dict(count),
                          id0_localized=located0,count_vector_exact=exact,failures=p['failures'],review_reasons=p['reasons'],
                          shared_detections=r['shared_yolo'],size_and_objects=p['objects'],events=r['events'],
                          processing_ms=p['processing_ms'],foreground_support=p['foreground_support'],
                          residual_excluded=p['residual_excluded'],residual_remaining=p['residual_remaining']))
    n=len(cases)
    stages={}
    for tag in ('PASS','FAIL'):
        tp=result[tag,tag]
        support=sum(result[tag,s] for s in STATUS)
        predicted=sum(result[y,tag] for y in ('PASS','FAIL'))
        stages[tag]=(ratio(tp,predicted),ratio(tp,support),ratio(2*tp,predicted+support))
    med,p95=map(float,np.percentile([r['processing_ms'] for r in cases],[50,95],method='linear'))
    common=dict(dataset=scope,scheme=scheme,scheme_name=LABELS[scheme],images=n)
    image=common|dict(accuracy=(result['PASS','PASS']+result['FAIL','FAIL'])/n,
        correct_pass=result['PASS','PASS'],correct_fail=result['FAIL','FAIL'],false_pass=result['FAIL','PASS'],false_fail=result['PASS','FAIL'],
        review=sum(result[y,'REVIEW'] for y in ('PASS','FAIL')),error=sum(result[y,'ERROR'] for y in ('PASS','FAIL')),
        balanced_accuracy=(stages['PASS'][1]+stages['FAIL'][1])/2,
        **{tag.lower()+'_'+k:v for tag,vals in stages.items() for k,v in zip(('precision','recall','f1'),vals,strict=True)},
        id0_support=obj['0']['support'],id0_localized=counts['located0'],id0_rejected=counts['rejected0'],
        id0_scene_false_pass=counts['pass0'],id0_scene_review=counts['review0'],id0_scene_fail=counts['fail0'],median_ms=med,p95_ms=p95,
        **{truth.lower()+'_as_'+s.lower():result[truth,s] for truth in ('PASS','FAIL') for s in STATUS})
    od=[common|dict(class_id=k,**v,precision=ratio(v['tp'],v['tp']+v['fp']),recall=ratio(v['tp'],v['support']),
                    f1=ratio(2*v['tp'],2*v['tp']+v['fp']+v['fn']),mean_matched_iou=ratio(v['iou'],v['tp'])) for k,v in obj.items()]
    cd=common|dict(exact_count_vector_accuracy=counts['exact']/n,exact_vectors=counts['exact'],
                   **{f'id{k}_count_mae':counts[k]/n for k in CLASSES})
    return image,od,cd,cases


def source_truth(folder):
    imgs=unique(read_csv(folder/'ground_truth_images.csv'))
    objs={k:[] for k in imgs}
    for row in read_csv(folder/'ground_truth_objects.csv'):
        objs[row['image_id']].append(row)
    return imgs,objs


def pin_sources():
    historical=load(BASE/'freeze.json')
    verify_files(historical['input_sha256']|historical['protected'])
    locked=historical['input_sha256']|historical['protected']
    files=[Path(__file__).resolve(), HERE/'selection_rule.md', SETTINGS, H3, QC, ROOT/'src/work_orders.py',
           Path(measure.__code__.co_filename), Path(assignment.__code__.co_filename), Path(variant.__code__.co_filename),
           Path(session.__code__.co_filename), DATA/'manifests/class_mapping.json']
    for part in ('inner_hole_optimization','geometry_assisted_recovery','quality_gate_calibration', 'foreground_guard_optimization'):
        files.extend(sorted((HERE.parent/'unet'/part/'scripts').glob('*.py')))
    for folder in (ROOT/'src/models/baseline3', ROOT/'src/stage3/unet'):
        files.extend(sorted(folder.glob('*.py')))
    files.append(ROOT/load(RELEASE/'size.json')['foreground']['background_path'])
    files.extend([ROOT/'src/improvements/unet_system_ablation.py',ROOT/'src/models/baseline1/features.py'])
    return locked|{key(p):sha(p) for p in files}


def engine():
    study, checkpoint=hardware()
    warm(study)
    return study, load(QC), load(H3), load(BASE/'freeze.json')['design']


def qualified_192(study,frame,raw,s,cfg,h3):
    a,_,capture,_,_,_,_=s
    if a['status']!='REVIEW':
        return a,capture.residual,0,0.
    # This archived comparator uses the same 192px path as prior D0 replay.
    _,_,orig,_=execute(study.native,frame,raw,REFERENCE)
    start=perf_counter()
    masks=Masks(study,frame,targets(raw,a,orig,'B'))
    (b,cb,_,_,times), saved=variant(masks,study,frame,raw,REFERENCE,a,orig,capture,cfg,h3,False,False)
    ms=(perf_counter()-start)*1000-masks.elapsed(True)['hole256_ms']
    return b,cb.residual,0,max(0.,ms)


def replay(folder, inventory, eng, modes, trace, explore=False):
    study,cfg,h3,design=eng
    proc=psutil.Process()
    read=set(r['image_id'] for r in read_trace(trace)) if trace.exists() else set()
    with trace.open('a',encoding='utf-8') as stream:
        for i,(name, path, digest) in enumerate(inventory,1):
            if name in read:
                continue
            assert sha(path)==digest, name
            frame=load_image_bgr(str(path))
            torch.cuda.reset_peak_memory_stats()
            before_cpu=proc.cpu_times()
            start=perf_counter()
            if explore:
                raw, answers, s, yolo=measure(study,frame,cfg,h3,design)
            else:
                raw, answers, s, yolo=final_pair(study,frame,cfg,h3,modes[-1])
            if 'Q' in modes:
                answers['Q']=qualified_192(study,frame,raw,s,cfg,h3)
            elapsed=perf_counter()-start
            after_cpu=proc.cpu_times()
            timings=s[-1]
            out={}
            for mode in modes:
                timing=timings|{'H3_cached_aux_ms':0.} if mode=='Q' else timings
                out[mode]=prediction(*answers[mode],timing,yolo,mode)
            row=dict(image_id=name,shared_yolo=raw['objects'],events=s[4],outcomes=out,eligible_semantic=len(s[5]),
                cpu_ms=1000*(after_cpu.user+after_cpu.system-before_cpu.user-before_cpu.system),
                measured_harness_wall_ms=elapsed*1000,rss_bytes=proc.memory_info().rss,
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                yolo_ms=yolo,timing=timings)
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); stream.flush()
            if i%10==0:
                print(f'{folder}: {i}/{len(inventory)}',flush=True)
    return read_trace(trace)


def final_pair(study,frame,cfg,h3,scheme):
    native=study.native
    native.detector.synchronize(); start=perf_counter()
    raw=native.detector.infer(frame,REFERENCE)
    native.detector.synchronize(); yolo=(perf_counter()-start)*1000
    s=session(study,frame,raw,REFERENCE,cfg,h3,check_cache=True)
    a,b,ca,cb,_,eligible,_=s
    residual=cb.residual.astype(bool) if cb.residual is not None else None
    result,left,removed,semantic=b,residual,0,0.
    if scheme=='C' and residual is not None and residual.any() and eligible:
        start=perf_counter()
        exclusion=np.zeros_like(residual)
        for obj,masks in eligible:
            region=sites(residual.shape,frame.shape[:2],obj,raw['objects'],masks)
            if region is not None:
                exclusion |= region[0]
        result,left,removed_px=judge(native,b,residual,exclusion,ca.components,native.foreground.config['parameters']['minimum_area'])
        removed=int(removed_px.sum()); semantic=(perf_counter()-start)*1000
        assert result['objects']==b['objects'] and np.array_equal(residual,left|removed_px)
    assert scheme in ('B','C')
    for v in (a,result):
        validate_result(v,'baseline3',frame.shape); validate_pair(raw,a,v,REFERENCE)
    assert a['status']=='REVIEW' or result==a
    return raw,{'A':(a,ca.residual,0,0.),scheme:(result,left,removed,semantic)},s,yolo


def public_replay():
    locked=pin_sources()
    eng=engine()
    old_val={(r['image_id'],r['variant']):r for r in read_csv(HISTORY/'per_image_results.csv')}
    map_mode=dict(zip('ABCDE',('A','B','C1','C2','C3'),strict=True))
    historical_stage2=unique(read_csv(STAGE2/'images.csv'))
    metrics, object_rows, count_rows=[],[],[]
    results={}
    for scope,part,case_file in [('Val80','validation','validation'),('Stage2 Test30','stage2_test','stage2_test')]:
        folder=PUBLIC/part
        imgs,objs=source_truth(folder)
        path=DATA/f'configs/expected_counts_{case_file}.json'
        cases=unique(load_cases(path)); assert set(cases)==set(imgs) and all(r['expected_counts']==REFERENCE for r in cases.values())
        provenance={r['image_id']:r['derived_sha256'] for r in read_csv(DATA/'manifests/provenance.csv') if r['kind']==part}
        trace=HERE/f'{part}_trace.jsonl'
        frames=replay(scope,[(n,folder/'images'/n,provenance[n]) for n in cases],eng,'ABCDEQ',trace,True)
        for row in frames:
            name=row['image_id']
            if part=='validation':
                for mode,prior in map_mode.items():
                    target=old_val[name,prior]; current=row['outcomes'][mode]
                    assert current['final']==target['final'] and current['residual_remaining']==int(target['residual_remaining']),(name,mode)
            else:
                assert row['outcomes']['A']['final']==historical_stage2[name]['status'], name
        results[scope]={}
        for m in LABELS:
            row,objects,counts,_=stats(frames,imgs,objs,m,scope)
            metrics.append(row|counts); object_rows.extend(objects); count_rows.append(counts)
            results[scope][m]=row
    verify_files(locked)
    write_csv(HERE/'candidate_comparison.csv',metrics)
    write_csv(HERE/'candidate_object_metrics.csv',object_rows)
    write_csv(HERE/'candidate_counting_metrics.csv',count_rows)
    elig=[]
    for m in 'BCDEQ':
        ok=all(v[m]['false_pass']<=v['A']['false_pass'] and v[m]['correct_fail']>=v['A']['correct_fail']
               and v[m]['id0_rejected']>=v['A']['id0_rejected'] for v in results.values())
        if ok:
            elig.append(m)
    best=max(elig,key=lambda m:(sum(v[m]['correct_pass']+v[m]['correct_fail'] for v in results.values()),
                -sum(v[m]['false_fail'] for v in results.values()),-results['Val80'][m]['p95_ms']))
    assert best in ('B','C'), best
    settings=load(SETTINGS); detector=load(RELEASE/'detector.json'); size=load(RELEASE/'size.json')
    evidence={a:sha(HERE/a) for a in ('candidate_comparison.csv','candidate_object_metrics.csv','candidate_counting_metrics.csv')}
    common=dict(frozen_at=datetime.now().astimezone().isoformat(),git_commit=git('rev-parse','HEAD'),
        working_tree=git('status','--short'),evaluation_code=key(Path(__file__).resolve()),hashes=locked,
        candidate_comparison_hashes=evidence, frozen_before_new_reserved_inference=True,old_reserved_scores_used=False,
        reference_counts=REFERENCE, expected_id0=0,match_iou=.50,class_map=load(DATA/'manifests/class_mapping.json'),
        detector_params=detector['inference'], foreground=size['foreground'], foreground_support_min=.03,
        calibration_path=size['calibration_path'], bands=load(RELEASE/'selection.json')['bands'],
        selected_by=key(HERE/'selection_rule.md'), target_dataset='the original Reserved90 90-image roster')
    for file,mode in [('frozen_reference_manifest.json','A'),('frozen_improved_manifest.json',best)]:
        weights=[detector['weights']]+([settings['checkpoint']] if mode!='A' else [])
        data=common|dict(scheme=mode,name=LABELS[mode],checkpoint_sha256={w:sha(ROOT/w) for w in weights},
                         h3_parameters=load(H3)['parameters']['H3'] if mode!='A' else None,
                         h3_gate=load(H3)['inner_gate'] if mode!='A' else None,c5_offsets=load(QC)['old_geometry']['offsets'] if mode!='A' else None,
                         semantic='full prequalified hole exclusion' if mode=='C' else None)
        with (HERE/file).open('x',encoding='utf-8') as f: json.dump(data,f,indent=2,ensure_ascii=False)
    print('FROZEN',best,flush=True)


def compact(row):
    return {k:json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in row.items()}


def final():
    ref, chosen=(load(HERE/f'frozen_{v}_manifest.json') for v in ('reference','improved'))
    assert ref['hashes']==chosen['hashes']
    verify_files(ref['hashes'])
    for n,h in ref['candidate_comparison_hashes'].items(): assert sha(HERE/n)==h
    audit=load(HERE/'dataset_audit_receipt.json')
    assert audit['status']=='PASS_WITH_LIMITATIONS'
    for n,h in audit['output_hashes'].items(): assert sha(HERE/n)==h
    for n,h in audit['input_hashes'].items(): assert sha(ROOT/n)==h
    mode=chosen['scheme']; trace=HERE/'stage3_inference_trace.jsonl'
    inventory=[(r['image_id'],ROOT/r['image_path'],r['sha256']) for r in read_csv(HERE/'stage3_manifest.csv')]
    frames=replay('Stage3 Reserved90',inventory,engine(),['A',mode],trace)
    assert len(frames)==len(inventory)==90
    imgs,objs=source_truth(HERE)
    metrics, conditions, details, oscores, cscores=[],[],[],[],[]
    for scope in ('overall','normal','crowded','edge'):
        subset=[r for r in frames if scope=='overall' or imgs[r['image_id']]['condition']==scope]
        for m in ('A',mode):
            row, objects, counts, cases=stats(subset,imgs,objs,m,scope)
            (metrics if scope=='overall' else conditions).append(row)
            oscores.extend(objects); cscores.append(counts)
            if scope=='overall': details.extend(cases)
    write_csv(HERE/'stage3_metrics.csv',metrics); write_csv(HERE/'condition_comparison.csv',conditions)
    write_csv(HERE/'object_detection_metrics.csv',oscores); write_csv(HERE/'counting_metrics.csv',cscores)
    write_csv(HERE/'per_image_results.csv',[compact(x) for x in details])
    verify_files(ref['hashes']|audit['input_hashes'])
    save(HERE/'execution_receipt.json',dict(selected=mode,frames=len(frames),replayed_previously_unblinded=True,
        frozen_manifests={p:sha(HERE/p) for p in ('frozen_reference_manifest.json','frozen_improved_manifest.json')},
        python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),ram_total=psutil.virtual_memory().total,
        gpu_total=torch.cuda.get_device_properties(0).total_memory,checkpoint_files_unchanged=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('select','final'))
    (public_replay if parser.parse_args().phase=='select' else final)()

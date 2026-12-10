"""No real camera/model benchmarks: isolated fixtures, reports deleted with tempdir."""
import csv
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scripts import benchmark_live as b


class BenchmarkTests(unittest.TestCase):
    def test_preflight_null_geometry_metadata_and_no_official_comparison(self):
        import cv2
        from src import model_registry
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg=root/'cfg.json';cfg.write_text('{}');cameras=[];calls=[]
            class Camera:
                finished=False;error=''
                def __init__(self,kind,value,config,journal):self.journal=journal;self.closed=0;cameras.append(self)
                def start(self):return self
                @property
                def latest(self):
                    image=np.full((3,4,3),40,np.uint8)
                    fid=self.journal.capture('camera',0,'FIXTURE',image,1,30,True)
                    return SimpleNamespace(frame_id=fid,image=image,available_at=time.perf_counter())
                def close(self):self.closed+=1
            def loader(mode,model,config):
                def infer(*args):
                    calls.append(model)
                    return dict(status='REVIEW',predicted_label=None,prediction_score=None,score_type='none',
                        objects=[],counts=None,non_catalogue_count=None,
                        inspection=None if model in ('baseline1','baseline2') else {'calibration_compatible':False})
                return SimpleNamespace(metadata={'calibration':None,'hardware':None,
                    'baseline3_mode':'H3+P1' if model=='final' else 'size_repaired_development'},synchronize=lambda:None,infer=infer)
            def resolve(model,config):
                return {'model_config':{'baseline3_mode':'size_repaired_development'},'bridge':'src.adapters.final:create_backend'},[]
            with patch.object(b,'ROOT',root),patch.object(b,'FrameProvider',Camera),patch.object(b,'load_backend',side_effect=loader), \
                 patch.object(model_registry,'resolve',side_effect=resolve),patch.object(b,'environment',return_value={}), \
                 patch.object(cv2,'namedWindow'),patch.object(cv2,'destroyWindow'),patch.object(b,'display_result',return_value=True):
                code=b.main(['--config',str(cfg),'--models',*b.MODELS,'--preflight','--frames','2','--warmup','1','--ready-frames','1'])
            self.assertEqual(code,0);self.assertEqual(len(calls),12)
            self.assertEqual(len(cameras),1);self.assertEqual(cameras[0].closed,1)
            out=next((root/'results/live_preflight').iterdir())
            config=json.loads((out/'run_config.json').read_text(encoding='utf-8'))
            self.assertEqual(config['evidence_status'],'PREFLIGHT_ONLY')
            self.assertEqual(config['latency_validity'],'NOT_VALID_FOR_OFFICIAL_LATENCY')
            self.assertEqual(config['calibration_status'],'CALIBRATION_NOT_VERIFIED')
            self.assertFalse((out/'realtime_comparison.csv').exists())
            self.assertTrue((out/'preflight_summary.csv').exists())

    def test_null_metadata_is_absent_but_malformed_metadata_is_an_error(self):
        self.assertEqual(b.optional_metadata(None,'calibration'),{})
        with self.assertRaises(TypeError):b.optional_metadata([],'calibration')

    def test_ctrl_c_after_first_model_saves_previous_samples_and_closes_session(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg=root/'cfg.json';cfg.write_text('{}');cameras=[]
            class Camera:
                finished=False;error=''
                def __init__(self,kind,value,config,journal):self.journal=journal;self.closed=0;cameras.append(self)
                def start(self):return self
                @property
                def latest(self):
                    image=np.full((3,4,3),40,np.uint8)
                    fid=self.journal.capture('camera',0,'FIXTURE',image,1,30,True)
                    return SimpleNamespace(frame_id=fid,image=image,available_at=time.perf_counter())
                def close(self):self.closed+=1
            def loader(mode,model,config):
                def infer(*args):
                    if model=='baseline2':raise KeyboardInterrupt
                    return dict(status='FAIL',predicted_label='FAIL',prediction_score=None,score_type='none',objects=[],counts=None,non_catalogue_count=None)
                return SimpleNamespace(metadata={},infer=infer,synchronize=lambda:None)
            with patch.object(b,'ROOT',root),patch.object(b,'FrameProvider',Camera),patch.object(b,'load_backend',side_effect=loader), \
                 patch.object(b,'environment',return_value={}):
                self.assertEqual(b.main(['--config',str(cfg),'--models','baseline1','baseline2','--frames','2','--warmup','1','--no-display']),1)
            self.assertEqual(len(cameras),1);self.assertEqual(cameras[0].closed,1)
            out=next((root/'results/live_benchmark').iterdir())
            rows=list(csv.DictReader((out/'baseline1_frame_latency.csv').open(encoding='utf-8-sig')))
            self.assertEqual(sum(r['phase']=='measure' and r['processing_status']=='OK' for r in rows),2)
            self.assertEqual(json.loads((out/'run_config.json').read_text(encoding='utf-8'))['run_status'],'INTERRUPTED')

    def test_driver_reconnects_are_bounded_and_every_handle_is_released(self):
        from src.camera import FrameProvider
        handles=[]
        class Closed:
            def __init__(self,*args):self.releases=0;handles.append(self)
            def isOpened(self):return False
            def release(self):self.releases+=1
        provider=FrameProvider('camera',0,dict(camera_backend='dshow',width=4,height=3,
            max_camera_reconnects=2,reconnect_seconds=0),b.CaptureLog([]),Closed).start()
        provider.thread.join(timeout=2)
        provider.close()
        self.assertTrue(provider.finished)
        self.assertEqual(len(handles),3)
        self.assertEqual(provider.lifecycle['reconnects'],2)
        self.assertEqual(provider.lifecycle['releases'],3)
        self.assertTrue(all(h.releases==1 for h in handles))
        self.assertIn('reconnect limit exhausted',provider.error)

    def test_four_models_real_capture_controller_opens_and_releases_once(self):
        """Real FrameProvider state machine, fake driver/models, no live evidence."""
        import cv2
        from src.camera import FrameProvider
        from src import model_registry
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg=root/'cfg.json'
            cfg.write_text(json.dumps(dict(camera_backend='dshow',width=12,height=10,reconnect_seconds=.001)))
            handles=[];loads=[];inferred=[]
            class Capture:
                def __init__(self,*args):self.releases=0;self.sets=[];handles.append(self)
                def isOpened(self):return True
                def set(self,*args):self.sets.append(args)
                def getBackendName(self):return 'FIXTURE'
                def read(self):time.sleep(.002);return True,np.full((10,12,3),40,np.uint8)
                def release(self):self.releases+=1
            def provider(kind,value,config,journal):
                return FrameProvider(kind,value,config,journal,capture_factory=Capture)
            def loader(mode,model,config):
                time.sleep(.02);loads.append(model)
                def infer(image,expected):
                    inferred.append(model)
                    base=dict(status='FAIL',predicted_label='FAIL',prediction_score=None,score_type='none')
                    if model in ('baseline1','baseline2'):
                        return dict(base,objects=[],counts=None,non_catalogue_count=None)
                    return dict(base,objects=[dict(detection_id=0,class_id=1,xmin=1.,ymin=1.,xmax=3.,ymax=3.,score=.9,
                        size_evidence={'measurement':{'dimensions':{'length':1},'status':'MEASURED_CANDIDATE'}})],
                        counts={'0':0,'1':1,'2':0,'3':0,'4':0,'5':0},non_catalogue_count=0,
                        inspection={'calibration_compatible':True})
                return SimpleNamespace(metadata={'baseline3_mode':'H3+P1' if model=='final' else 'size_repaired_development'},
                                       synchronize=lambda:None,infer=infer)
            def resolve(model,config):
                return {'model_config':{'baseline3_mode':'size_repaired_development'},'bridge':'src.adapters.final:create_backend'},[]
            with patch.object(b,'ROOT',root),patch.object(b,'FrameProvider',side_effect=provider),patch.object(b,'load_backend',side_effect=loader), \
                 patch.object(model_registry,'resolve',side_effect=resolve),patch.object(b,'environment',return_value={}), \
                 patch.object(cv2,'namedWindow'),patch.object(cv2,'destroyWindow'),patch.object(b,'display_result',return_value=True):
                b.main(['--config',str(cfg),'--models',*b.MODELS,'--frames','2','--warmup','1','--ready-frames','1'])
            self.assertEqual(loads,list(b.MODELS));self.assertEqual(len(handles),1)
            self.assertEqual(handles[0].releases,1);self.assertEqual(len(handles[0].sets),2)
            self.assertEqual(len(inferred),12)
            out=next((root/'results/live_benchmark').iterdir())
            config=json.loads((out/'run_config.json').read_text(encoding='utf-8'))
            self.assertEqual(config['camera_lifecycle']['successful_opens'],1)
            self.assertEqual(config['camera_lifecycle']['releases'],1)
            self.assertEqual(config['camera_lifecycle']['reconnects'],0)
            rows=list(csv.DictReader((out/'frame_latency.csv').open(encoding='utf-8-sig')))
            ids=[r['frame_id'] for r in rows if r['phase'] in ('warmup','measure')]
            self.assertEqual(len(ids),len(set(ids)))
            self.assertEqual(sum(r['phase']=='initialize' for r in rows),1)
            for model in b.MODELS:
                self.assertTrue((out/(model+'_frame_latency.csv')).exists())
                measured=[r for r in rows if r['model']==model and r['phase']=='measure']
                self.assertEqual(len(measured),2)
                self.assertTrue(all(float(r['processing_latency_ms'])<20 for r in measured))
            self.assertEqual(len(config['model_transitions']),4)

    def test_final_calibration_guard_and_no_computational_substitute(self):
        with self.assertRaisesRegex(ValueError,'skipped size branch'):
            b.require_size_scope('final',{'inspection':{'calibration_compatible':False}})
        with self.assertRaises(SystemExit):
            b.main(['--models','final','--mode','computational'])

    def test_primary_live_statistics_include_display_and_failed_attempts(self):
        rows=[dict(model='final',phase='measure',processing_status='OK',processing_latency_ms=2.,
                   live_latency_ms=v,pixel_sha256=str(i),available_perf=float(i),display_done_perf=i+v/1000)
              for i,v in enumerate((10.,20.,30.))]
        rows.append(dict(model='final',phase='measure',processing_status='ERROR',processing_latency_ms=999.))
        s=b.statistics(rows,'final',3,0)
        self.assertEqual(s['median_ms'],2.)
        self.assertEqual(s['live_median_ms'],20.)
        self.assertEqual(s['live_p95_ms'],29.)
        self.assertEqual(s['live_valid_frames'],3)
        self.assertEqual(s['failed_frames'],1)
        self.assertTrue(s['requested_protocol_complete'])

    def test_display_boundary_uses_p07_render_imshow_and_event_pump(self):
        import cv2
        from src import p07_ui
        calls=[]
        with patch.object(p07_ui,'present',side_effect=lambda *a:(calls.append('render') or np.zeros((2,2,3),np.uint8))), \
             patch.object(cv2,'imshow',side_effect=lambda *a:calls.append('imshow')), \
             patch.object(cv2,'waitKey',side_effect=lambda *a:(calls.append('waitKey') or -1)):
            self.assertTrue(b.display_result(None,{}, {},'final',{}))
        self.assertEqual(calls,['render','imshow','waitKey'])

    def test_final_pair_retries_valid_frames_records_resolution_and_releases_camera(self):
        import cv2
        from src import model_registry
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg=root/'cfg.json';cfg.write_text('{}')
            cameras=[];calls={};configs=[]
            class Camera:
                finished=False;error=''
                def __init__(self,kind,value,config,journal):
                    self.journal=journal;self.n=0;self.closed=False;cameras.append(self);configs.append(config)
                def start(self):return self
                @property
                def latest(self):
                    self.n+=1;image=np.full((3,4,3),self.n,np.uint8)
                    fid=self.journal.capture('camera',0,'FIXTURE',image,1,30,True)
                    return SimpleNamespace(frame_id=fid,image=image,available_at=time.perf_counter())
                def close(self):self.closed=True
            def loader(mode,model,config):
                calls[model]=0
                def infer(image,counts):
                    calls[model]+=1
                    if calls[model]==1:raise RuntimeError('FIXTURE transient error')
                    return dict(status='REVIEW',predicted_label=None,prediction_score=None,score_type='none',
                        objects=[],counts=None,non_catalogue_count=None,
                        inspection={'calibration_compatible':True})
                return SimpleNamespace(metadata={'baseline3_mode':'size_repaired_development' if model=='baseline3' else 'H3+P1'},
                                       synchronize=lambda:None,infer=infer)
            def resolve(model,config):
                return {'model_config':{'baseline3_mode':'size_repaired_development'},'bridge':'src.adapters.final:create_backend'},[]
            with patch.object(b,'ROOT',root),patch.object(b,'FrameProvider',Camera),patch.object(b,'load_backend',side_effect=loader), \
                 patch.object(model_registry,'resolve',side_effect=resolve),patch.object(b,'environment',return_value={}), \
                 patch.object(cv2,'namedWindow'),patch.object(cv2,'destroyWindow'),patch.object(b,'display_result',return_value=True):
                self.assertEqual(b.main(['--config',str(cfg),'--frames','2','--warmup','0','--ready-frames','1',
                                         '--width','4','--height','3']),1)
            self.assertEqual(calls,{'baseline3':3,'final':3})
            self.assertEqual(len(cameras),1);self.assertTrue(cameras[0].closed)
            self.assertEqual((configs[0]['width'],configs[0]['height']),(4,3))
            out=next((root/'results/live_benchmark').iterdir())
            rows=list(csv.DictReader((out/'realtime_comparison.csv').open(encoding='utf-8-sig')))
            self.assertTrue(all(r['valid_new_frames']=='2' and r['failed_attempts']=='1' for r in rows))
            config=json.loads((out/'run_config.json').read_text(encoding='utf-8'))
            self.assertIn('--width 4',config['command'])

    def test_computational_mismatch_runs_real_routines_without_spec_decision(self):
        import copy
        from src.models.baseline3 import size_repaired as v2
        calls=[]
        raw=dict(status='REVIEW',predicted_label=None,prediction_score=None,score_type='none',
            counts={'0':1,'1':1,'2':0,'3':0,'4':0,'5':0},non_catalogue_count=1,
            objects=[dict(detection_id=0,class_id=1,xmin=50.,ymin=50.,xmax=100.,ymax=100.,score=.9),
                     dict(detection_id=1,class_id=0,xmin=105.,ymin=60.,xmax=120.,ymax=80.,score=.8)],
            inspection=dict(calibration_compatible=False,measurement_calls=0,measurement_complete=0))
        native=SimpleNamespace(calibration={'frame_size':[3024,4032],'px_per_mm':[35.,35.]},
            selection={'selected':{'1':{'parameters':{'test':1,'targeted':False}}},'bands':{'1':{}}},
            specifications=[{'class_id':1}],foreground=object())
        backend=SimpleNamespace(native=native,metadata={'baseline3_mode':'size_repaired_development'},
            infer=lambda frame,expected:(calls.append('infer') or raw),synchronize=lambda:calls.append('sync'))
        before=copy.deepcopy(native.calibration);image=np.full((720,1280,3),30,np.uint8)
        measurement=dict(status='MEASURED_CANDIDATE',reason='',dimensions={'length':{'mm_estimate':999.,'line_xy':[[1,2],[3,4]]}},
            diagnostics={},contours_xy=[[[1,2],[3,4],[5,6]]])
        with patch.object(v2,'measure_object',return_value=measurement) as measure,patch.object(
                v2,'assess',return_value=('OUTSIDE_DEVELOPMENT_BAND',[],{})) as assess,patch.object(
                v2,'foreground_conservation',return_value={'counts_complete':False}) as foreground:
            result=b.ComputationalBackend(backend).infer(image,{str(i):1 for i in range(1,6)})
        self.assertEqual(calls,['infer']);measure.assert_called_once();assess.assert_called_once();foreground.assert_called_once()
        args=measure.call_args
        self.assertEqual(args.args[0].shape,(98,98,3))
        self.assertEqual(args.kwargs['target_box'],[24.,24.,74.,74.])
        self.assertTrue(args.kwargs['excluded_boxes'])
        self.assertEqual(native.calibration,before)
        self.assertEqual(result['counts'],raw['counts']);self.assertEqual([o['class_id'] for o in result['objects']],[1,0])
        self.assertNotIn('size_evidence',raw['objects'][0])
        self.assertEqual(result['status'],'REVIEW');self.assertIsNone(result['predicted_label']);self.assertIsNone(result['prediction_score'])
        self.assertEqual(result['inspection']['measurement_calls'],1)
        self.assertFalse(result['inspection']['calibration_compatible'])
        self.assertFalse(result['inspection']['physical_dimensions_valid'])
        self.assertFalse(result['objects'][0]['size_evidence']['measurement']['dimensions']['length']['physical_mm_valid'])
        b.require_size_scope('baseline3',result,'computational')
        with self.assertRaises(ValueError):b.require_size_scope('baseline3',result)

    def test_computational_mode_rejects_missing_workload_marker(self):
        with self.assertRaisesRegex(ValueError,'wrapper'):
            b.require_size_scope('baseline3',{'inspection':{'calibration_compatible':False}},'computational')

    def test_computational_error_is_not_masked_as_missing_marker(self):
        result={'status':'ERROR','message':'original geometry exception'}
        b.require_size_scope('baseline3',result,'computational')
        self.assertEqual(result['message'],'original geometry exception')

    def test_computational_mode_requires_repaired_v2(self):
        with self.assertRaisesRegex(ValueError,'v2'):
            b.ComputationalBackend(SimpleNamespace(metadata={'baseline3_mode':'yolo_frozen'}))

    def test_full_size_benchmark_rejects_incompatible_calibration(self):
        with self.assertRaisesRegex(ValueError,'skipped size branch'):
            b.require_size_scope('baseline3',{'inspection':{'calibration_compatible':False}})

    def test_size_scope_check_does_not_invent_a_classifier_capability(self):
        b.require_size_scope('baseline1',{'status':'PASS'})
        b.require_size_scope('baseline3',{'inspection':{'calibration_compatible':True}})

    def test_statistics_include_fail_review_exclude_warmup_errors(self):
        rows=[]
        for value,status in [(1,'PASS'),(2,'FAIL'),(3,'REVIEW')]:
            rows.append(dict(model='baseline1',phase='measure',processing_status='OK',final_status=status,
                             processing_latency_ms=value,pixel_sha256=str(value)))
        rows += [dict(model='baseline1',phase='warmup',processing_status='OK',processing_latency_ms=999),
                 dict(model='baseline1',phase='measure',processing_status='ERROR',processing_latency_ms=999),
                 dict(model='baseline1',phase='measure',processing_status='CAPTURE_ERROR')]
        s=b.statistics(rows,'baseline1',4,1)
        self.assertEqual(s['median_ms'],2);self.assertAlmostEqual(s['p95_ms'],2.9)
        self.assertEqual(s['coverage'],3/5);self.assertEqual(s['failed_frames'],2)
        self.assertEqual(s['processing_coverage'],.75);self.assertEqual(s['minimum_20_status'],'INSUFFICIENT')
        self.assertIsNone(s['processing_fps']);self.assertEqual(s['theoretical_serial_capacity_fps'],500)

    def test_gpu_sync_boundaries_and_complete_infer(self):
        calls=[]
        backend=SimpleNamespace(synchronize=lambda:calls.append('sync'),infer=lambda im,c:(calls.append('infer') or
          dict(status='REVIEW',predicted_label=None,prediction_score=None,score_type='none',objects=[],counts=None,non_catalogue_count=None)))
        def clock():calls.append('clock');return 1 if calls.count('clock')==1 else 1.25
        with patch.object(b.time,'perf_counter',side_effect=clock):
            result,ms=b.process(backend,SimpleNamespace(image=np.zeros((2,2,3),np.uint8)),{},'baseline1')
        self.assertEqual(calls,['sync','clock','infer','sync','clock']);self.assertEqual(ms,250)
        self.assertEqual(result['status'],'REVIEW')

    def test_freshness_rejects_old_packet(self):
        old=SimpleNamespace(frame_id=1,available_at=1)
        provider=SimpleNamespace(latest=old,finished=True)
        self.assertIsNone(b.fresh_frame(provider,2,0,.01))
        self.assertIsNone(b.fresh_frame(provider,0,1,.01))

    def test_minimum_twenty_and_identical_stream_warning(self):
        rows=[dict(model='baseline1',phase='measure',processing_status='OK',processing_latency_ms=2,
                   pixel_sha256=str(i)) for i in range(20)]
        self.assertEqual(b.statistics(rows,'baseline1',20,0)['minimum_20_status'],'MET_NEW_READ_PROTOCOL')
        for r in rows:r['pixel_sha256']='same'
        self.assertEqual(b.statistics(rows,'baseline1',20,0)['minimum_20_status'],'MET_NEW_READ_PROTOCOL')

    def test_cli_exports_and_camera_release_in_temporary_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg=root/'cfg.json';cfg.write_text(json.dumps({'camera_backend':'auto','width':2,'height':2}))
            cameras=[];calls=[]
            class Camera:
                def __init__(self,kind,value,config,journal):
                    self.journal=journal;self.finished=False;self.error='';self.closed=False;cameras.append(self)
                def start(self):return self
                @property
                def latest(self):
                    image=np.full((2,2,3),10+len(calls),np.uint8)
                    fid=self.journal.capture('camera',0,'SYNTHETIC_FIXTURE',image,1,30,True)
                    return SimpleNamespace(frame_id=fid,image=image,available_at=time.perf_counter())
                def close(self):self.closed=True
            backend=SimpleNamespace(metadata={'model':'baseline1'},synchronize=lambda:None,
                 infer=lambda image,counts:(calls.append(1) or dict(status='FAIL',predicted_label='FAIL',
                     prediction_score=.9,score_type='prob',objects=[],counts=None,non_catalogue_count=None)))
            with patch.object(b,'ROOT',root),patch.object(b,'FrameProvider',Camera),patch.object(b,'load_backend',return_value=backend),patch.object(
                    b,'environment',return_value={'cpu':'SYNTHETIC','gpu':[],'dependencies':{}}):
                code=b.main(['--config',str(cfg),'--models','baseline1','--frames','2','--warmup','1','--no-display'])
            self.assertEqual(code,1)  # Does not meet 20; fixture data must never qualify as real evidence.
            self.assertTrue(cameras[0].closed);self.assertEqual(len(calls),3)
            out=next((root/'results/live_benchmark').iterdir())
            self.assertTrue(all((out/n).exists() for n in ['frame_latency.csv','summary.csv','run_config.json','report.md','capture_events.csv']))
            with (out/'summary.csv').open(encoding='utf-8-sig') as f:s=next(csv.DictReader(f))
            self.assertEqual(s['successful_frames'],'2')

    def test_reject_yolo_only_before_environment_or_capture(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cfg.json';p.write_text(json.dumps({'model_config':{'baseline3_mode':'yolo_frozen'}}))
            with patch.object(b,'environment',side_effect=AssertionError('hardware queried')):
                with self.assertRaises(SystemExit):b.main(['--config',str(p),'--models','baseline3'])

    def test_capture_failure_and_interrupt_export_partial_results_and_release(self):
        for interrupt in (False,True):
            with self.subTest(interrupt=interrupt),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);cfg=root/'cfg.json';cfg.write_text('{}');cameras=[]
                class BrokenCamera:
                    finished=True;error='SYNTHETIC read failure'
                    def __init__(self,kind,value,config,journal):self.journal=journal;self.closed=False;cameras.append(self)
                    def start(self):self.journal.capture('camera',0,'SYNTHETIC',None,1,0,False);return self
                    @property
                    def latest(self):
                        if interrupt:raise KeyboardInterrupt
                        return None
                    def close(self):self.closed=True
                with patch.object(b,'ROOT',root),patch.object(b,'FrameProvider',BrokenCamera),patch.object(
                    b,'load_backend',return_value=SimpleNamespace(metadata={})),patch.object(
                    b,'environment',return_value={'cpu':'SYNTHETIC','gpu':[],'dependencies':{}}):
                    self.assertEqual(b.main(['--config',str(cfg),'--models','baseline1','--frames','1','--warmup','1','--no-display']),1)
                self.assertTrue(cameras[0].closed)
                out=next((root/'results/live_benchmark').iterdir())
                config=json.loads((out/'run_config.json').read_text(encoding='utf-8'))
                self.assertEqual(config['run_status'],'INTERRUPTED' if interrupt else 'ABORTED')
                with (out/'frame_latency.csv').open(encoding='utf-8-sig') as stream:
                    self.assertTrue(any(r['processing_status']=='CAPTURE_ERROR' for r in csv.DictReader(stream)))

    def test_shared_camera_black_startup_is_not_warmup_or_measured(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg=root/'cfg.json';cfg.write_text('{}');cameras=[];inferred=[]
            class Camera:
                finished=False;error=''
                def __init__(self,kind,value,config,journal):
                    self.journal=journal;self.reads=0;self.closed=0;self.starts=0;cameras.append(self)
                def start(self):self.starts+=1;return self
                @property
                def latest(self):
                    self.reads+=1
                    im=np.full((3,4,3),0 if self.reads<=2 else 10+self.reads,np.uint8)
                    fid=self.journal.capture('camera',0,'FIXTURE',im,1,29.5,True)
                    return SimpleNamespace(frame_id=fid,image=im,available_at=time.perf_counter())
                def close(self):self.closed+=1
            def loader(mode,model,config):
                def infer(image,expected):
                    self.assertGreater(image.max(),1);inferred.append(int(image.max()))
                    return dict(status='FAIL',predicted_label='FAIL',prediction_score=.9,score_type='prob',objects=[],counts=None,non_catalogue_count=None)
                return SimpleNamespace(metadata={'hardware':{'device':'cpu'}},synchronize=lambda:None,infer=infer)
            with patch.object(b,'ROOT',root),patch.object(b,'FrameProvider',Camera),patch.object(b,'load_backend',side_effect=loader),patch.object(
                    b,'environment',return_value={'cpu':'FIXTURE','gpu':[],'dependencies':{}}):
                self.assertEqual(b.main(['--config',str(cfg),'--models','baseline1','baseline2','--frames','2','--warmup','1','--no-display']),1)
            self.assertEqual(len(cameras),1);self.assertEqual(cameras[0].starts,1);self.assertEqual(cameras[0].closed,1)
            self.assertEqual(len(inferred),6)
            out=next((root/'results/live_benchmark').iterdir())
            with (out/'frame_latency.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
            self.assertEqual(sum(r['processing_status']=='SKIPPED_BLACK' for r in rows),2)
            initial={r['frame_id'] for r in rows if r['phase']=='initialize'}
            sampled={r['frame_id'] for r in rows if r['phase'] in ('warmup','measure')}
            self.assertFalse(initial & sampled);self.assertEqual(len(sampled),6)
            config=json.loads((out/'run_config.json').read_text(encoding='utf8'))
            self.assertEqual(config['camera_session']['initialization']['skipped_black_frames'],2)
            self.assertEqual(config['model_runs']['baseline2']['initialization']['skipped_black_frames'],0)
            self.assertEqual(config['model_runs']['baseline2']['actual_resolutions'],[[4,3]])
            self.assertEqual(config['model_runs']['baseline2']['capture_fps_observed']['last'],29.5)
            with (out/'summary.csv').open(encoding='utf-8-sig') as f:summaries=list(csv.DictReader(f))
            self.assertTrue(all(s['warmup_acquired']=='1' and s['successful_frames']=='2' for s in summaries))

    def test_persistent_black_times_out_without_inference(self):
        events=[];observer=b.CaptureLog(events);info={'actual_resolutions':[],'actual_backends':[]};rows=[]
        class Black:
            finished=False;error=''
            @property
            def latest(self):
                im=np.zeros((2,2,3),np.uint8)
                fid=observer.capture('camera',0,'FIXTURE',im,1,30,True)
                return SimpleNamespace(frame_id=fid,image=im,available_at=time.perf_counter())
        with self.assertRaisesRegex(TimeoutError,'initialization timeout'):
            b.wait_camera_ready(Black(),observer,'baseline1',info,rows,.01,3)
        self.assertEqual(info['initialization']['status'],'TIMEOUT')
        self.assertGreater(info['initialization']['skipped_black_frames'],0)
        self.assertTrue(all(r['phase']=='initialize' for r in rows))
        self.assertEqual(b.statistics(rows,'baseline1',100,20)['successful_frames'],0)
        self.assertEqual(b.statistics(rows,'baseline1',100,20)['initialization_timeouts'],1)


if __name__=='__main__':unittest.main()

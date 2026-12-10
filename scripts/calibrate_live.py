"""Capture a fixed live rig and fit an explicit independent ruler profile.

No frozen weights, photo calibration, size intervals or approval flags change.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from src.camera import FrameProvider
from scripts.benchmark_live import CaptureLog, fresh_frame, wait_camera_ready


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(image, title):
    points=[]
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    def mouse(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONUP and len(points)<2:points.append([x,y])
    cv2.setMouseCallback(title,mouse)
    try:
        while True:
            view=image.copy()
            for p in points:cv2.circle(view,tuple(p),5,(0,0,255),2)
            if len(points)==2:cv2.line(view,tuple(points[0]),tuple(points[1]),(0,255,0),1)
            cv2.putText(view,'Click TWO tick centres; Enter=accept, R=reset, Esc=abort',(15,30),0,.55,(0,0,255),2)
            cv2.imshow(title,view);key=cv2.waitKey(20)&255
            if key in (13,10) and len(points)==2:return points
            if key==ord('r'):points.clear()
            if key==27:raise KeyboardInterrupt
    finally:cv2.destroyWindow(title)


def fit_scale(x, y, x_mm, y_mm, checks, check_mm, max_error):
    if any(not math.isfinite(v) or v<=0 for v in (x_mm,y_mm,check_mm,max_error)):
        raise ValueError('Actual ruler spans and check budget must be positive')
    dx=np.asarray(x[1],float)-x[0];dy=np.asarray(y[1],float)-y[0]
    if abs(dx[0])<20 or abs(dy[1])<20 or abs(dx[1])>.1*abs(dx[0]) or abs(dy[0])>.1*abs(dy[1]):
        raise ValueError('Use clearly visible, axis-aligned ruler spans of at least 20 pixels')
    ppm=[abs(float(dx[0]))/x_mm,abs(float(dy[1]))/y_mm]
    records=[]
    for i,points in enumerate(checks,1):
        delta=np.asarray(points[1],float)-points[0]
        measured=float(np.linalg.norm(delta/ppm));error=abs(measured-check_mm)
        records.append(dict(image=f'check_{i}.png',points=points,known_mm=check_mm,
                            estimated_mm=measured,error_mm=error,passed=error<=max_error))
    if len(records)!=5 or not all(r['passed'] for r in records):
        raise ValueError('Independent ruler checks failed: '+json.dumps(records))
    # Image consistency and pixel-picking resolution only, not an absolute
    # caliper error bound or a manufacturing tolerance.
    consistency=max(r['error_mm']/check_mm for r in records)+2/min(abs(dx[0]),abs(dy[1]))
    return ppm,records,consistency


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    capture=sub.add_parser('capture');capture.add_argument('--output',type=Path,required=True)
    capture.add_argument('--camera',type=int,default=0);capture.add_argument('--width',type=int,default=1280)
    capture.add_argument('--height',type=int,default=720);capture.add_argument('--capture-backend',default='dshow',choices=['dshow','msmf','any'])
    fit=sub.add_parser('fit');fit.add_argument('--output',type=Path,required=True)
    for key in ['x-mm','y-mm','check-mm','max-check-error-mm']:fit.add_argument('--'+key,type=float,required=True)
    fit.add_argument('--conditions',required=True,help='Lens/zoom/distance/work-plane/lighting settings actually used')
    fit.add_argument('--confirm-fixed-setup',action='store_true',required=True)
    args=p.parse_args();folder=args.output.resolve()
    if not folder.is_relative_to(ROOT):p.error('Keep runtime artifacts inside this project')
    if args.action=='capture':
        folder.mkdir(parents=True,exist_ok=False)
        cfg=json.loads((ROOT/'config/p07.json').read_text())
        cfg.update(width=args.width,height=args.height,camera_backend=args.capture_backend,max_camera_reconnects=0)
        observer=CaptureLog([]);info={'actual_resolutions':[],'actual_backends':[]};provider=FrameProvider('camera',args.camera,cfg,observer)
        try:
            provider.start();wait_camera_ready(provider,observer,'calibration',info,[],30,3)
            cv2.namedWindow('Calibration capture',cv2.WINDOW_AUTOSIZE)
            print('X: horizontal ruler; Y: vertical ruler; 1-5: independent centre/corner checks; B: empty background; Q: finish',flush=True)
            while True:
                packet=provider.latest
                if provider.finished:raise RuntimeError(provider.error)
                if packet is None:time.sleep(.01);continue
                view=packet.image.copy()
                cv2.putText(view,'X/Y rulers | 1-5 checks | B empty table | Q finish',(15,30),0,.55,(0,0,255),2)
                cv2.imshow('Calibration capture',view);key=cv2.waitKey(20)&255
                if key in (ord('q'),27):break
                name={ord('x'):'ruler_x.png',ord('y'):'ruler_y.png',ord('b'):'background.png',
                      **{ord(str(i)):f'check_{i}.png' for i in range(1,6)}}.get(key)
                if name:
                    fresh=fresh_frame(provider,time.perf_counter(),packet.frame_id,5)
                    if fresh is None or int(fresh.image.max())<=1:raise RuntimeError('No valid fresh capture')
                    target=folder/name
                    if target.exists():raise FileExistsError('Do not overwrite captures: '+str(target))
                    ok,encoded=cv2.imencode('.png',fresh.image)
                    if not ok:raise RuntimeError('PNG encoding failed')
                    encoded.tofile(str(target))
                    print('Saved',target,flush=True)
        finally:
            provider.close();cv2.destroyAllWindows()
            (folder/'capture.json').write_text(json.dumps(dict(camera=args.camera,requested_backend=args.capture_backend,requested_size=[args.width,args.height],
                actual=info,lifecycle=provider.lifecycle),indent=2)+'\n')
    else:
        if (folder/'profile.json').exists():raise FileExistsError('Profile already frozen; use a new capture folder')
        names=['ruler_x.png','ruler_y.png',*[f'check_{i}.png' for i in range(1,6)],'background.png']
        images={n:cv2.imdecode(np.fromfile(folder/n,np.uint8),cv2.IMREAD_COLOR) for n in names}
        if any(v is None for v in images.values()):raise ValueError('Missing capture image')
        sizes={tuple(v.shape[1::-1]) for v in images.values()}
        if len(sizes)!=1:raise ValueError('Capture dimensions changed')
        x=pick(images['ruler_x.png'],'Horizontal ruler');y=pick(images['ruler_y.png'],'Vertical ruler')
        checks=[pick(images[f'check_{i}.png'],f'Independent ruler check {i}') for i in range(1,6)]
        ppm,records,consistency=fit_scale(x,y,args.x_mm,args.y_mm,checks,args.check_mm,args.max_check_error_mm)
        profile=dict(schema='p07-live-calibration/v1',calibration_id=folder.name,frame_size=list(next(iter(sizes))),
            px_per_mm=ppm,axis_points={'x':x,'y':y},axis_known_mm=[args.x_mm,args.y_mm],checks=records,
            relative_scale_consistency=consistency,check_passed=True,fixed_setup_confirmed=True,conditions=args.conditions,
            max_check_error_mm=args.max_check_error_mm,physical_acceptance='NOT_VERIFIED',instructor_approved=False,
            scope='Fixed-plane image-ruler scale only; no distortion/height-parallax/caliper truth claim',
            files_sha256={n:sha(folder/n) for n in names+['capture.json']})
        (folder/'profile.json').write_text(json.dumps(profile,indent=2)+'\n')
        config=json.loads((ROOT/'config/p07.json').read_text());config['live_calibration']=(folder/'profile.json').relative_to(ROOT).as_posix()
        config.update(width=profile['frame_size'][0],height=profile['frame_size'][1],camera_backend=json.loads((folder/'capture.json').read_text())['requested_backend'])
        (folder/'p07_live.json').write_text(json.dumps(config,indent=2)+'\n')
        print('Image-ruler checks passed; physical part/tolerance acceptance remains pending. px/mm:',ppm)
        print('GUI and benchmark --config',folder/'p07_live.json')


if __name__=='__main__':main()

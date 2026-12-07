"""Prepare close-ups of annotated washer apertures for visual safety review."""
from collections import Counter
from pathlib import Path
import argparse
from math import hypot

import cv2
import numpy as np

from audit import GT, HERE, read_csv, reserved_images, write_csv
from compare import boxes, coordinates
from src.models.baseline1.features import load_image_bgr


def crops(out):
    truth = {r['image_id']:r for r in read_csv(GT/'ground_truth_images.csv')}
    annotated = boxes(read_csv(GT/'ground_truth_objects.csv'))
    tiles, rows = [], []
    for path in reserved_images():
        items = [o for o in annotated[path.name] if o['ignore']=='0']
        id0_type = truth[path.name]['non_catalogue_type']
        washers = [o for o in items if o['class_id']=='5' or (o['class_id']=='0' and 'washer' in id0_type.lower())]
        if not washers:
            continue
        frame = load_image_bgr(str(path))
        for wash in washers:
            x0,y0,x1,y1 = coordinates(wash)
            diameter = max(x1-x0,y1-y0)
            peers = []
            for peer in items:
                if peer is wash:
                    continue
                a,b,c,d = coordinates(peer)
                gap = hypot(max(0,a-x1,x0-c),max(0,b-y1,y0-d))/diameter
                if gap <= .5:
                    peers.append((peer['object_id'],peer['class_id'],round(gap,3)))
            cx,cy = (x0+x1)/2,(y0+y1)/2
            radius = .95*diameter
            roi=frame[max(0,int(cy-radius)):min(frame.shape[0],int(cy+radius+1)),
                      max(0,int(cx-radius)):min(frame.shape[1],int(cx+radius+1))]
            scale=min(160/roi.shape[0],174/roi.shape[1])
            photo=cv2.resize(roi,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            tile=np.zeros((185,174,3),np.uint8)
            left=(174-photo.shape[1])//2
            tile[23:23+photo.shape[0],left:left+photo.shape[1]]=photo
            title=f"{path.stem} [{len(rows)+1}] ID{wash['class_id']}"
            cv2.putText(tile,title,(3,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1,cv2.LINE_AA)
            rows.append(dict(index=len(rows)+1,image_id=path.name,gt_object_id=wash['object_id'],
                             possible_washer=wash['class_id']=='0',condition=truth[path.name]['condition'],
                             non_catalogue_type=id0_type,nearby=peers,nearby_id0=sum(x[1]=='0' for x in peers),
                             touching_or_overlapping_boxes=sum(x[2]==0 for x in peers)))
            tiles.append(tile)
    dest=out/'audit_visuals'
    dest.mkdir(exist_ok=True)
    write_csv(out/'washer_safety_index.csv',rows)
    for i in range(0,len(tiles),20):
        chunk=tiles[i:i+20]
        chunk.extend(np.zeros_like(chunk[0]) for _ in range((-len(chunk))%5))
        image=np.vstack([np.hstack(chunk[k:k+5]) for k in range(0,len(chunk),5)])
        ok, data=cv2.imencode('.jpg',image)
        assert ok
        data.tofile(str(dest/f'washer_safety_{i//20+1:02}.jpg'))
    print(len(rows),len({r['image_id'] for r in rows}),sum(bool(r['nearby_id0']) for r in rows),
          sum(bool(r['touching_or_overlapping_boxes']) for r in rows),Counter(r['possible_washer'] for r in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE)
    crops(parser.parse_args().out)

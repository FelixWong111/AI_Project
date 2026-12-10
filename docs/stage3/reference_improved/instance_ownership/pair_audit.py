"""Confirm that pair-level separation claims require two scored silhouettes."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from run import HERE, V002, BOX, METHODS, load, read_csv, predictions, table


def close(a,b):
    a,b=np.asarray(a),np.asarray(b)
    gap=np.linalg.norm(np.maximum(0,np.maximum(a[:2]-b[2:],b[:2]-a[2:])))
    return gap<=.15*np.linalg.norm(a[2:]-a[:2])


def main():
    gt={r['instance_id']:r for r in load(V002/'accepted/instances.json')}
    snapshot=predictions()
    result=read_csv(HERE/'per_instance_results.csv')
    cases=defaultdict(list)
    for r in result:
        if r['scoring_status']=='SCORED':
            cases[r['method'],r['image_id']].append(r)
    rows=[]
    for (method,name),objects in cases.items():
        for a,b in combinations(objects,2):
            x,y=gt[a['instance_id']],gt[b['instance_id']]
            p,q=([snapshot[name][int(o['detection_id'])][k] for k in BOX] for o in (a,b))
            if not (close(x['bbox'],q) and close(y['bbox'],p)):
                continue
            certified=a['instance_separation_success']!='' and b['instance_separation_success']!=''
            rows.append(dict(method=method,image_id=name,partition=a['partition'],scene_group=a['scene_group'],
                first=a['instance_id'],second=b['instance_id'],first_family=a['label_family'],second_family=b['label_family'],
                two_supported_predictions=True,both_neighbors_coverage='COMPLETE' if certified else 'PARTIAL_OR_NO_MASK_GROUND_TRUTH',
                pair_separated=a['instance_separation_success']=='True' and b['instance_separation_success']=='True' if certified else None))
    assert rows and set(r['method'] for r in rows)==set(METHODS)
    table(HERE/'joint_separation.csv',rows)


if __name__=='__main__':
    main()

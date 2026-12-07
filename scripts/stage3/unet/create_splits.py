"""Freeze grouped development splits. Independent test requires external specimen evidence."""
import argparse
import itertools
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from src.stage3.unet import annotations as db


def joined_groups(records):
    images = {r['image_id']:r for r in records}
    parent = {i:i for i in images}

    def find(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    def join(i,j):
        a,b = sorted((find(i),find(j)))
        parent[b]=a

    keys={}
    for i,r in images.items():
        for field in ('scene_group','physical_object_id','pixel_sha256'):
            value=r[field]
            if value and value!='UNKNOWN':
                join(i,keys.setdefault((field,value),i))
    near=[]
    for (i,a),(j,b) in itertools.combinations(images.items(),2):
        dist=(int(a['phash'],16)^int(b['phash'],16)).bit_count()
        if dist<=8:
            join(i,j)
            near.append([i,j,dist])
    groups=defaultdict(list)
    for r in records:
        groups[find(r['image_id'])].append(r)
    return groups,near


def allocate(records,seed,prior=None):
    groups,near=joined_groups(records)
    if prior is None:
        # Keep known specialty specimens in training only. Use public scene groups for
        # internal validation so views from a specialty specimen cannot populate it.
        candidates=[g for g,items in groups.items() if all(r['source_dataset']=='train' for r in items)]
        rng=random.Random(seed)
        desired=Counter(r['family'] for r in records)
        amount=max(3, round(len(candidates)*.28))
        if len(candidates)<=amount:
            raise ValueError('Insufficient independent public scene groups for internal validation')

        def score(names):
            subset=[r for g in names for r in groups[g]]
            counts=Counter(r['family'] for r in subset)
            both=all(any(k in key for key in counts) and
                     sum(v-counts[key] for key,v in desired.items() if k in key)>0 for k in ('washer','screw'))
            return (both,-sum(abs(counts[k]-.22*n)/(1+n) for k,n in desired.items()))

        validation=set(max((rng.sample(candidates,amount) for _ in range(1024)),key=score))
        mapping={g:'val' if g in validation else 'train' for g in groups}
    else:
        mapping={}
        for group,items in groups.items():
            roles={prior[r['image_id']] for r in items if r['image_id'] in prior}
            if len(roles)>1:
                raise ValueError('New evidence connects previously separate splits; resolve before training')
            mapping[group]=roles.pop() if roles else 'train'
    partitions=defaultdict(list)
    for group,rows in groups.items():
        for r in rows:
            if prior and mapping[group] in ('val','test') and r['image_id'] not in prior:
                partitions['held_related_to_holdout'].append((group,r))
            else:
                partitions[mapping[group]].append((group,r))
    for part in ('train','val'):
        if not all(any(k in r['family'] for _,r in partitions[part]) for k in ('washer','screw')):
            raise ValueError(f'{part} lacks accepted washer or screw examples')
    return partitions,near


def freeze(records,out,seed,prior_dir=None):
    prior=None
    if prior_dir:
        prior={r['image_id']:part for part in ('train','val','test')
               if (prior_dir/(part+'.csv')).is_file() for r in db.read_csv(prior_dir/(part+'.csv'))}
        expected={r for r,p in prior.items() if p=='test'}
        if expected-{r['image_id'] for r in records}:
            raise ValueError('Previously frozen test membership is missing')
    parts,near=allocate(records,seed,prior)
    out.mkdir(parents=True,exist_ok=False)
    fields=('instance_id','image_id','original_image_path','source_dataset','scene_group','physical_object_id','family')
    summary=dict(seed=seed,independent_test='NOT_AVAILABLE' if not parts.get('test') else 'FROZEN_FROM_PARENT',
                 near_phash_edges=near,partitions={})
    for name,items in parts.items():
        rows=[dict(split_group=g,**{f:r[f] for f in fields}) for g,r in items]
        db.write_csv(out/(name+'.csv'),rows)
        summary['partitions'][name]=dict(instances=len(rows),images=len({r['image_id'] for r in rows}),
            groups=len({g for g,_ in items}),scenes=len({r['scene_group'] for r in rows}),
            known_specimens=sorted({r['physical_object_id'] for r in rows if r['physical_object_id']!='UNKNOWN'}),
            unknown_specimen_instances=sum(r['physical_object_id']=='UNKNOWN' for r in rows),
            families=dict(Counter(r['family'] for r in rows)))
    db.write_json(out/'split_summary.json',summary)
    (out/'split_audit.md').write_text('# U-Net 分组划分\n\n'
        '按场景、已知实物、像素哈希以及 pHash 汉明距离≤8 的连接分量分组。'
        '公开来源缺少实物映射。内部 Val 只选公开场景，可检查场景隔离，实物泛化待验证。'
        '专项已编号实物留在开发训练侧，同一实物的旧专项回归图片不参与本次实验。\n\n'
        f'独立 Test 为 `{summary["independent_test"]}`。种子 {seed}，详细数量见 split_summary.json。\n',
        encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('data/stage3/unet/dataset_v001'))
    parser.add_argument('--version',default='split_v001')
    parser.add_argument('--prior',type=Path)
    parser.add_argument('--seed',type=int,default=1205)
    args=parser.parse_args()
    if not args.version.startswith('split_v') or not args.version[7:].isdigit():
        parser.error('Use split_vNNN')
    if (args.version != 'split_v001' or args.dataset.name != 'dataset_v001') and not args.prior:
        parser.error('Updated data require the previous split via --prior')
    result=freeze(db.read_json(args.dataset/'accepted/instances.json'),
                  args.dataset/'splits'/args.version,args.seed,args.prior)
    print(result)


if __name__=='__main__':
    main()

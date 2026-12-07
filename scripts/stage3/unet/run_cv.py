"""Auxiliary three-fold scene CV on the pilot training side only."""
import argparse
from pathlib import Path
import sys

from sklearn.model_selection import GroupKFold

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.stage3.unet.train import run
from src.stage3.unet import annotations as db


def run_cv(dataset,split,config,out,resume=False):
    rows=db.read_csv(split/'train.csv')
    locked={r['split_group'] for r in rows if r['physical_object_id']!='UNKNOWN'}
    fixed=[r for r in rows if r['split_group'] in locked]
    public=[r for r in rows if r['split_group'] not in locked]
    groups=[r['split_group'] for r in public]
    folds=list(GroupKFold(n_splits=3).split(public,groups=groups))
    for _,val in folds:
        if not all(any(kind in public[i]['family'] for i in val) for kind in ('washer','screw')):
            raise ValueError('Auxiliary fold lacks accepted coverage for both families')
    out.mkdir(parents=True,exist_ok=resume)
    records=[]
    for number,(train,val) in enumerate(folds,1):
        name=f'cv_fold_{number}'
        folder=split/name
        a=[*fixed,*[public[i] for i in train]]
        b=[public[i] for i in val]
        if resume and folder.is_dir():
            if db.read_csv(folder/'train.csv')!=a or db.read_csv(folder/'val.csv')!=b:
                raise ValueError('Existing cross-validation split differs from current input')
        else:
            folder.mkdir(exist_ok=False)
            db.write_csv(folder/'train.csv',a)
            db.write_csv(folder/'val.csv',b)
        print(f'{name}: {len(a)}/{len(b)} instances',flush=True)
        if not (resume and (out/name/'training.json').is_file()):
            run(dataset,folder,config,out/name,resume=resume and (out/name/'last.pt').is_file())
        stat=db.read_json(out/name/'training.json')
        records.append(dict(fold=number,train_instances=len(a),val_instances=len(b),
                            val_groups=sorted({r['split_group'] for r in b}),
                            best_epoch=stat['best_epoch'],macro_dice=stat['best_val_macro_dice']))
    db.write_json(out/'summary.json',dict(scope='Training-side grouped exploratory CV; known specimens remain in fold training and pilot validation untouched',
                    folds=records))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('data/stage3/unet/dataset_v001'))
    parser.add_argument('--split-version',default='split_v001')
    parser.add_argument('--config',type=Path,default=Path('config/improvements/unet_pilot.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    run_cv(args.dataset,args.dataset/'splits'/args.split_version,args.config,args.output,args.resume)


if __name__=='__main__':
    main()

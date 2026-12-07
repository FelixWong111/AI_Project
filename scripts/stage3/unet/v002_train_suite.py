"""Train three fixed U-Net designs and group-respecting data ablations."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys

import torch
import torchvision

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.stage3.unet.train import load_checkpoint, load_rows, make_model, run
from src.stage3.unet import annotations as db
from src.stage3.unet.dataset import RoiDataset

PROTOCOL=db.ROOT/'config/improvements/unet_v002_protocol.json'
RUNS=db.ROOT/'outputs/stage3/unet/runs'
NAMES=dict(A='v002_light_unet',B='v002_resnet18_random',C='v002_resnet18_pretrained')


def subsets(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['split_group']].append(r)
    choices=[]
    for seed in (711,823):
        shuffled=list(groups)
        random.Random(seed).shuffle(shuffled)
        dp={(0,0):()}
        for k in shuffled:
            w=sum('washer' in r['family'] for r in groups[k])
            s=len(groups[k])-w
            for (a,b),picked in list(dp.items()):
                if a+w<=39 and b+s<=25:
                    dp.setdefault((a+w,b+s),(*picked,k))
        ranked=sorted(dp.items(),key=lambda p:(2*abs(p[0][1]-10)+abs(p[0][0]-38),
                     -len(p[1])))
        chosen=next(set(g) for (w,s),g in ranked if w and s and set(g) not in choices)
        choices.append(chosen)
    return [[r for r in rows if r['split_group'] in group] for group in choices]


def suite():
    if not torch.cuda.is_available():
        raise RuntimeError('The fixed comparison requires the requested CUDA device')
    props=torch.cuda.get_device_properties(0)
    experiment=db.read_json(PROTOCOL)
    weights=experiment['pretrained']
    assert db.sha(db.ROOT/weights)==experiment['pretrained_sha256']
    split=db.dataset_split(db.ROOT/db.CURRENT_DATASET)
    dataset=db.ROOT/db.CURRENT_DATASET
    protected=db.read_json(dataset/'cleanup_baseline.json')['frozen_split_sha256']
    assert all(db.sha(db.ROOT/p)==h for p,h in protected.items())
    train,val=[load_rows(dataset,split,p) for p in ('train','val')]
    assert len(train)==127 and len(val)==20
    assert len({r['scene_group'] for r in train})==55 and len({r['scene_group'] for r in val})==4
    assert not {r['image_id'] for r in train}&{r['image_id'] for r in val}
    assert all(r['instance_id']!='H100.jpg#1' for r in train+val)
    assert sum(r.get('boundary_audit_status')==db.BOUNDARY_STATUS for r in train+val)==11
    pilot=RUNS/'pilot_v001'
    historical=db.read_json(pilot/'training.json')
    assert db.sha(pilot/'best.pt')==historical['best_sha256']
    for p,h in historical['provenance'].items():
        assert db.sha(db.ROOT/p)==h
    original,_=load_checkpoint(pilot/'best.pt','cpu')
    old_size=sum(p.numel() for p in original.parameters())
    assert old_size==488052
    common={k:v for k,v in experiment.items() if k not in ('pretrained','pretrained_sha256','seeds')}
    configs=RUNS/'v002_comparison/configs'
    configs.mkdir(parents=True,exist_ok=True)
    prepared=(RoiDataset(train,common,train=True),RoiDataset(val,common))
    frozen_train=db.read_csv(split/'train.csv')
    spec=[]
    for i,subset in enumerate(subsets(frozen_train),1):
        path=configs/f'ablation_{i}_train.csv'
        if path.exists(): assert db.read_csv(path)==subset
        else: db.write_csv(path,subset)
        picked={r['instance_id'] for r in subset}
        summary=dict(groups=len({r['split_group'] for r in subset}),scenes=len({r['scene_group'] for r in subset}),
                     classes=dict(Counter(r['family'] for r in subset)))
        spec.append((path,summary,[i for i,r in enumerate(train) if r['instance_id'] in picked]))
    # Verify C loads the official first layer and that B/C have identical randomly initialized decoders.
    torch.manual_seed(42)
    b=make_model(dict(common,encoder='resnet18',encoder_weights=None),fresh=True)
    torch.manual_seed(42)
    c=make_model(dict(common,encoder='resnet18',encoder_weights=weights),fresh=True)
    state=torch.load(db.ROOT/weights,weights_only=True,map_location='cpu')
    assert torch.equal(c.encoder[0][0].weight,state['conv1.weight'])
    assert not torch.equal(b.encoder[0][0].weight,c.encoder[0][0].weight)
    assert all(torch.equal(x,y) for x,y in zip(b.decoder.parameters(),c.decoder.parameters()))
    assert all(torch.equal(x,y) for x,y in zip(b.classifier.parameters(),c.classifier.parameters()))
    del original,b,c,state
    db.write_json(configs.parent/'preflight.json',dict(
        python=sys.version,torch=str(torch.__version__),torchvision=torchvision.__version__,cuda=torch.version.cuda,
        gpu=props.name,gpu_bytes=props.total_memory,pretrained=weights,pretrained_sha256=experiment['pretrained_sha256'],
        torchvision_weights='IMAGENET1K_V1',pretrained_tensor_verified=True,identical_seed_decoder_verified=True,
        pilot_parameters=old_size,train=127,val=20,protocol_sha256=db.sha(PROTOCOL),
        ablations=[s for _,s,_ in spec],validation_split_hashes=protected))
    def execute(key,seed,config,data,output):
        actual=dict(common,**config,seed=seed)
        path=configs/f'{key}_{seed}.json'
        if path.exists(): assert db.read_json(path)==actual
        else: db.write_json(path,actual)
        if (output/'training.json').exists():
            recorded=db.read_json(output/'training.json')
            assert recorded['config']==actual
            print('Reuse',key,seed,flush=True)
            return
        print('Training',key,seed,flush=True)
        run(dataset,split,path,output,resume=(output/'last.pt').is_file(),datasets=data)
    for seed in experiment['seeds']:
        for key in NAMES:
            execute(key,seed,dict(encoder='tiny' if key=='A' else 'resnet18',
                        encoder_weights=weights if key=='C' else None),prepared,RUNS/NAMES[key]/f'seed_{seed}')
    for i,(path,_,indices) in enumerate(spec,1):
        data=(torch.utils.data.Subset(prepared[0],indices),prepared[1])
        # The trainer's summary needs the actual manifest subset.
        data[0].rows=[train[j] for j in indices]
        for seed in experiment['seeds']:
            execute(f'ablation_{i}',seed,dict(encoder='tiny',encoder_weights=None,train_subset=db.reference(path)),
                    data,RUNS/'v002_data_ablation'/f'subset_{i}'/f'seed_{seed}')


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    suite()

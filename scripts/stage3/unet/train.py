"""Train an isolated ROI segmentation pilot from a frozen development split."""
import argparse
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from src.stage3.unet import annotations as db
from src.stage3.unet.dataset import RoiDataset
from src.stage3.unet.model import UNet, masked_loss, masks_from_logits


def load_rows(dataset,split,part):
    manifest=db.read_json(dataset/'accepted/instances.json')
    by_id={r['instance_id']:r for r in manifest}
    if not split.resolve().is_relative_to(dataset.resolve()):
        raise ValueError('Split must belong to the data version')
    rows=[by_id[x['instance_id']] for x in db.read_csv(split/(part+'.csv'))]
    allowed=db.allowed_sources()
    for r in rows:
        whitelist=allowed[0] if r['source_dataset']=='train' else allowed[1]
        if (r['image_id'] not in whitelist or
                r['original_image_path']!=whitelist[r['image_id']]['image_path']):
            raise ValueError('Source outside permitted development data')
        image=db.ROOT/r['original_image_path']
        if db.sha(image)!=r['source_sha256']:
            raise ValueError(f'Source image changed: {image.name}')
    return rows


def make_model(config, fresh=False):
    return UNet(config['encoder'],config['base'],config['encoder_weights'] if fresh else None)


def save_checkpoint(path,state):
    temp=path.with_suffix('.partial')
    torch.save(state,temp)
    for attempt in range(5):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==4:
                raise
            time.sleep(.1*2**attempt)


def load_checkpoint(path,device):
    state=torch.load(path,map_location=device,weights_only=True)
    model=make_model(state['config']).to(device)
    model.load_state_dict(state['model'])
    return model,state


def iterate(model,loader,device,threshold,optimizer=None,*,channel_stats=None):
    model.train(optimizer is not None)
    losses=[]
    scores=[]
    with torch.set_grad_enabled(optimizer is not None):
        for x,y,active in loader:
            x,y,active=(v.to(device) for v in (x,y,active))
            logits=model(x)
            loss=masked_loss(logits,y,active)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            losses.extend([loss.item()]*len(x))
            pred=masks_from_logits(logits.detach(),threshold)[active]
            truth=y[active].bool()
            intersection=(pred&truth).sum(dim=(1,2))
            denominator=pred.sum(dim=(1,2))+truth.sum(dim=(1,2))
            dice=2*intersection/denominator.clamp_min(1)
            scores.extend(dice.tolist())
            if channel_stats is not None:
                iou=intersection/(denominator-intersection).clamp_min(1)
                for c,d,j in zip(active.nonzero()[:,1].tolist(),dice.tolist(),iou.tolist()):
                    channel_stats[c].append((d,j))
    return float(np.mean(losses)),float(np.mean(scores))


def run(dataset,split,config_path,output,resume=False,*,datasets=None):
    config=db.read_json(config_path)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    seed=config['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(4)
    provenance={db.reference(p):db.sha(p) for p in
                (split/'train.csv',split/'val.csv',dataset/'accepted/instances.json',config_path)}
    if datasets is None:
        rows=load_rows(dataset,split,'train')
        if config.get('train_subset'):
            path=db.ROOT/config['train_subset']
            picked={r['instance_id'] for r in db.read_csv(path)}
            rows=[r for r in rows if r['instance_id'] in picked]
            if {r['instance_id'] for r in rows}!=picked:
                raise ValueError('Ablation subset escapes the frozen train split')
        train=RoiDataset(rows,config,train=True)
        val=RoiDataset(load_rows(dataset,split,'val'),config)
    else:
        train,val=datasets
    if config.get('train_subset'):
        path=db.ROOT/config['train_subset']
        provenance[db.reference(path)]=db.sha(path)
    if config.get('encoder_weights'):
        path=db.ROOT/config['encoder_weights']
        provenance[db.reference(path)]=db.sha(path)
    train_loader=DataLoader(train,batch_size=config['batch_size'],shuffle=True)
    val_loader=DataLoader(val,batch_size=config['batch_size'])
    if resume:
        model,old=load_checkpoint(output/'last.pt',device)
        if old['provenance']!=provenance:
            raise ValueError('Data/config identity changed; use a new run')
    else:
        output.mkdir(parents=True,exist_ok=False)
        model=make_model(config,fresh=True).to(device)
        if config.get('isolated_training_rng'):
            torch.manual_seed(seed)
        old={}
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'])
    logs=old.get('logs',[])
    best=old.get('best_dice',-1.0)
    best_epoch=old.get('best_epoch',0)
    seconds=old.get('seconds',0)
    if resume:
        optimizer.load_state_dict(old['optimizer'])
        random.setstate(old['python_rng'])
        torch.set_rng_state(old['torch_rng'].cpu())
        if device.type=='cuda':
            torch.cuda.set_rng_state(old['cuda_rng'].cpu())
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started=time.perf_counter()
    print(f'device={device} train={len(train)} val={len(val)}',flush=True)
    for i in range(len(logs)+1,config['epochs']+1):
        if len(logs)>=config.get('min_epochs',0) and len(logs)-best_epoch>=config['patience']:
            break
        epoch_start=time.perf_counter()
        learning_rate=config['learning_rate']
        if config.get('schedule')=='cosine':
            learning_rate*=.1+.9*(1+np.cos(np.pi*(i-1)/max(1,config['epochs']-1)))/2
            for group in optimizer.param_groups:
                group['lr']=float(learning_rate)
        train_stats,val_stats=[[] for _ in db.LABELS],[[] for _ in db.LABELS]
        train_loss,train_dice=iterate(model,train_loader,device,config['threshold'],optimizer,channel_stats=train_stats)
        val_loss,val_dice=iterate(model,val_loader,device,config['threshold'],channel_stats=val_stats)
        record=dict(epoch=i,train_loss=train_loss,val_loss=val_loss,train_dice=train_dice,val_dice=val_dice,
                    learning_rate=float(learning_rate),epoch_seconds=time.perf_counter()-epoch_start)
        for prefix, values in (('train',train_stats),('val',val_stats)):
            record[f'{prefix}_iou']=float(np.mean([j for group in values for _,j in group]))
            for label,group in zip(db.LABELS,values):
                record[f'{prefix}_{label}_dice']=float(np.mean([d for d,_ in group])) if group else None
                record[f'{prefix}_{label}_iou']=float(np.mean([j for _,j in group])) if group else None
        logs.append(record)
        improved=val_dice>best+1e-5
        if improved:
            best,best_epoch=val_dice,i
        peak=max(old.get('peak_gpu_bytes',0),torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None
        state=dict(config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),provenance=provenance,
                   best_dice=best,best_epoch=best_epoch,logs=logs,seconds=seconds+time.perf_counter()-started,
                   peak_gpu_bytes=peak,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
        if improved:
            checkpoint={k:v for k,v in state.items() if k not in ('optimizer','python_rng','torch_rng','cuda_rng')}
            save_checkpoint(output/'best.pt',checkpoint)
        save_checkpoint(output/'last.pt',state)
        columns=list(dict.fromkeys(k for row in logs for k in row))
        db.write_csv(output/'epochs.csv',logs,columns)
        print(f'{i:02d} loss {train_loss:.4f}/{val_loss:.4f}  validation Dice {val_dice:.4f}',flush=True)
    final=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
    db.write_json(output/'training.json',dict(config=config,provenance=provenance,epochs=len(final['logs']),
        best_epoch=final['best_epoch'],best_val_macro_dice=final['best_dice'],seconds=final['seconds'],
        peak_gpu_bytes=final['peak_gpu_bytes'],parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        torch=str(torch.__version__),cuda=torch.version.cuda,training_images=len({r['image_id'] for r in train.rows}),
        validation_images=len({r['image_id'] for r in val.rows}),validation_scope='internal scene-level development',
        best_sha256=db.sha(output/'best.pt'),last_sha256=db.sha(output/'last.pt')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=db.CURRENT_DATASET)
    p.add_argument('--split-version')
    p.add_argument('--config',type=Path,default=Path('config/improvements/unet_pilot.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    run(args.dataset,db.dataset_split(args.dataset,args.split_version),args.config,args.output,args.resume)


if __name__=='__main__':
    main()

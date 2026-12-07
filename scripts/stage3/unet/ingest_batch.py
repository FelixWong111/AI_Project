"""Audit returned annotations and append a versioned local segmentation registry."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from src.stage3.unet import annotations as db


def ingest(batch, package, versions, version, parent=None):
    inputs = sorted(batch.rglob('*.json'))
    if not inputs:
        raise ValueError('No returned LabelMe JSON found')
    dataset = versions/version
    if dataset.exists():
        raise FileExistsError(dataset)
    history = []
    seen = {}
    image_records = []
    records = []
    if parent:
        old = versions/parent
        history = db.read_csv(old/'batch_registry.csv')
        image_records = db.read_csv(old/'image_registry.csv')
        records = db.read_json(old/'accepted/instances.json')
        seen = {r['image_id']:r for r in image_records}
    if any(r['batch_id']==batch.name for r in history):
        raise ValueError('Duplicate batch ID from parent registry')
    received = Counter(p.name.casefold() for p in inputs)
    expected = defaultdict(list)
    for t in db.read_csv(package/'target_manifest.csv'):
        expected[t['image_id']].append(t)
    known_images = db.source_records(package)
    raw_counts = Counter()
    boundary_acceptances = db.approved_screw_boundaries()
    ledger = []
    initial_count = len(records)
    paired = 0
    added_images = []
    source_hashes = {}
    seen_pixels = {r['pixel_sha256'] for r in image_records}
    for path in inputs:
        row = known_images.get(path.name.casefold())
        image_id = row['image_id'] if row else path.name
        if row is None or received[path.name.casefold()]!=1 or image_id in seen or row['pixel_sha256'] in seen_pixels:
            ledger.append(dict(image_id=image_id,group_id='',status='EXCLUDED',reason='DUPLICATE_OR_SOURCE_NOT_ALLOWED',
                               action='核对批次、来源清单、文件身份或历史登记'))
            continue
        try:
            raw = db.read_json(path)
            raw_counts.update(x['label'] for x in raw['shapes'] if x['shape_type']=='polygon')
            returned,original,im,size,phash = db.image_evidence(path,row,package)
            paired+=1
            source_hashes.update({db.reference(path):db.sha(path),db.reference(im):db.sha(im),
                                  db.reference(package/row['package_annotation_path']):db.sha(package/row['package_annotation_path']),
                                  db.reference(package/row['package_image_path']):db.sha(package/row['package_image_path'])})
            accepted,issues = db.validate_targets(row,expected[image_id],returned,original,size,boundary_acceptances)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            ledger.append(dict(image_id=image_id,group_id='',status='EXCLUDED',reason=str(exc),
                               action='修正文件配对或标注格式后重新提交'))
            continue
        im_record = {k:row[k] for k in ('image_id','source_dataset','original_image_path','scene_group',
                                      'scene_id','physical_object_id','pixel_sha256')}
        im_record.update(returned_json=db.reference(path),returned_sha256=db.sha(path),
                         phash=f'{phash:016x}',batch_id=batch.name,source_sha256=row['source_sha256'])
        added_images.append(im_record)
        seen_pixels.add(row['pixel_sha256'])
        for target in accepted:
            records.append({**im_record,**target,'instance_id':f'{image_id}#{target["group_id"]}'})
            note = 'SHARED_EDGE_RASTER_QUANTIZATION' if target['raster_boundary_offset_px'] else ''
            note = target.get('boundary_audit_status', note)
            if target['rectangle_description_normalized']:
                note = 'DESCRIPTION_ONLY_CHANGE' + (' / '+note if note else '')
            ledger.append(dict(image_id=image_id,group_id=target['group_id'],status='ACCEPTED',reason=note,action=''))
        for g,reason,action in issues:
            ledger.append(dict(image_id=image_id,group_id=g,status='EXCLUDED',reason=reason,action=action))
    audit = dict(batch_id=batch.name,returned_json=len(inputs),paired_images=paired,
                 expected_instances=sum(len(expected[im['image_id']]) for im in added_images),
                 polygon_counts=dict(raw_counts),accepted_instances=len(records)-initial_count,
                 accepted_images=len({r['image_id'] for r in records[initial_count:]}),
                 excluded_targets=len({(r['image_id'],r['group_id']) for r in ledger if r['status']=='EXCLUDED'}),
                 review_images=sorted({r['image_id'] for r in ledger if r['status']=='EXCLUDED'}),
                 source_sha256=source_hashes)
    (dataset/'accepted').mkdir(parents=True,exist_ok=False)
    db.write_json(dataset/'annotation_audit.json',audit)
    db.write_csv(dataset/'annotation_audit.csv',ledger)
    db.write_csv(dataset/'batch_registry.csv',[*history,dict(batch_id=batch.name,source=db.reference(batch),
        dataset_version=version,received_json=len(inputs),accepted_instances=len(records)-initial_count)])
    db.write_csv(dataset/'image_registry.csv',[*image_records,*added_images],
                 fields=['image_id','source_dataset','original_image_path','scene_group','scene_id','physical_object_id',
                         'pixel_sha256','returned_json','returned_sha256','phash','batch_id','source_sha256'])
    db.write_json(dataset/'accepted/instances.json',records)
    fields=('instance_id','image_id','group_id','source_dataset','original_image_path','returned_json',
            'scene_group','physical_object_id','family','class_id','batch_id')
    db.write_csv(dataset/'accepted/annotation_manifest.csv',[{k:r[k] for k in fields} for r in records],fields)
    (dataset/'annotation_audit.md').write_text(
        f'# 标注验收\n\n收到 {len(inputs)} 份，配对 {paired} 张。验收目标 {len(records)-initial_count} 个。'
        f'异常目标或记录 {audit["excluded_targets"]} 个。\n\n'
        '共享边缘量化与已批准的逐实例边界例外分别记录。训练 Mask 保留包含关系，原始 Polygon 不变。'
        '明显越界、原框改动或缺框目标隔离。原数据和回传文件保持原样。\n\n'
        '| 图片 | 组号 | 异常 | 建议 |\n| --- | --- | --- | --- |\n' +
        ''.join(f"| {r['image_id']} | {r['group_id']} | {r['reason']} | {r['action']} |\n"
                for r in ledger if r['status']=='EXCLUDED'),encoding='utf-8')
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir',type=Path,required=True)
    parser.add_argument('--package-dir',type=Path,default=Path('outputs/unet_annotation_package'))
    parser.add_argument('--version',default='dataset_v001')
    parser.add_argument('--parent')
    args=parser.parse_args()
    if not args.version.startswith('dataset_v') or not args.version[9:].isdigit():
        parser.error('Use dataset_vNNN')
    if args.version != 'dataset_v001' and not args.parent:
        parser.error('New versions require --parent for duplicate protection')
    if args.parent and (not args.parent.startswith('dataset_v') or not args.parent[9:].isdigit()):
        parser.error('Parent must be a dataset_vNNN version')
    audit=ingest(args.batch_dir.resolve(),args.package_dir.resolve(),db.ROOT/'data/stage3/unet',
                 args.version,args.parent)
    print({k:v for k,v in audit.items() if k!='source_sha256'})


if __name__=='__main__':
    main()

"""Archive the U-Net annotation handoffs and verify disposable copies, without deleting files."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from src.stage3.unet import annotations as db
from scripts.stage3.prepare_unet_annotation import jpeg_without_private_metadata, clean_png

ROOT=db.ROOT
REG=ROOT/'data/stage3/unet'
ARCH=REG/'archive'
PACK=ROOT/'outputs/unet_annotation_package'
EVIDENCE=ROOT/'outputs/stage3/unet/final_intake_20261206'
REWORK=ROOT/'docs/stage3/unet/batch01_02_reaudit/batch01_02_revision_v2_pending'


def digest(data):
    return sha256(data).hexdigest()


def allowed_images():
    result={}
    for rows in db.allowed_sources():
        for name,row in rows.items():
            result[name]=ROOT/row['image_path']
    return result


def canonical_copy(path,method):
    data=path.read_bytes()
    if method=='jpeg_without_private_metadata':
        return jpeg_without_private_metadata(data)
    if method=='clean_png':
        return clean_png(data)
    return data


def archived_bytes(logical, entries=None):
    if entries is None:
        entries = db.read_json(ARCH/'path_index.json')
    entry = entries[logical]
    if 'source' in entry:
        data = canonical_copy(ROOT/entry['source'],entry['method'])
    elif 'archive' in entry:
        with ZipFile(ARCH/entry['archive']) as archive_file:
            data = archive_file.read(entry['member'])
    else:
        raise ValueError('This delivery ZIP is indexed by its recoverable members')
    if digest(data)!=entry['sha256']:
        raise ValueError(f'Archived content differs: {logical}')
    return data


def archive():
    ARCH.mkdir(parents=True,exist_ok=False)
    directories=[ROOT/'batch_01_02_20261205',*sorted(ROOT.glob('P03_*20261206'))]
    assert len(directories)==3 and all(p.is_dir() for p in directories)
    stale=sorted((ROOT/'outputs/stage3/unet').glob('intake_draft_*'))
    draft=EVIDENCE.with_name(EVIDENCE.name+'_draft')
    targets=[PACK,REWORK,*stale,*([draft] if draft.exists() else []),*directories]
    assert all(p.resolve().is_relative_to(ROOT) and not p.is_symlink() for p in targets)
    official=allowed_images()
    manifest=db.read_csv(PACK/'annotation_manifest.csv')
    target_rows=db.read_csv(PACK/'target_manifest.csv')
    assert len([r for r in manifest if r['batch']=='batch_03_remaining'])==422
    targets_by_image={}
    for r in target_rows:
        targets_by_image.setdefault(r['image_id'],[]).append(r)
    known_copies={}
    for r in manifest:
        name=r['image_id']; original=official[name]
        assert db.reference(original)==r['original_image_path']
        raw=original.read_bytes()
        assert digest(raw)==r['source_sha256']
        photo=PACK/r['package_image_path']
        checksum=db.sha(photo)
        assert checksum==r['package_sha256']
        method='copy'
        if checksum!=r['source_sha256']:
            method='clean_png' if photo.suffix.lower()=='.png' else 'jpeg_without_private_metadata'
            assert digest(canonical_copy(original,method))==checksum
        known_copies[checksum]=dict(source=db.reference(original),method=method)
        j=db.read_json(PACK/r['package_annotation_path'])
        assert j['imagePath']==name
        if r['original_annotation_path']!='NONE':
            assert j['shapes']==db.read_json(ROOT/r['original_annotation_path'])['shapes']
            for task in targets_by_image[name]:
                rect=j['shapes'][int(task['rectangle_number'])-1]
                assert db.rectangle(rect).tolist()==json.loads(task['bbox_xyxy'])
        else:
            assert not j['shapes'] and all(not x['bbox_xyxy'] for x in targets_by_image[name])
    # Keep the historical source and candidate identity manifests immediately readable.
    metadata=ARCH/'handoff_metadata'
    metadata.mkdir()
    for n in ('annotation_manifest.csv','target_manifest.csv','dataset_summary.csv'):
        shutil.copyfile(PACK/n,metadata/n)
    shutil.copyfile(PACK/'batch_03_screw_expansion_20261205/candidate_inventory.csv',metadata/'batch03_candidate_inventory.csv')
    entries={}
    loose_files={}
    previous_returns=ARCH/'P03_returns.zip'
    recoverables=ARCH/'handoff_evidence.zip'
    stored=set()

    def remember(logical,data,z,h=None):
        h=h or digest(data)
        if h in known_copies:
            entries[logical]=dict(sha256=h,**known_copies[h])
        else:
            if h not in stored:
                z.writestr('blobs/'+h,data)
                stored.add(h)
            entries[logical]=dict(sha256=h,archive=recoverables.name,member='blobs/'+h)

    with ZipFile(previous_returns,'x',ZIP_DEFLATED,compresslevel=6) as zr, \
         ZipFile(recoverables,'x',ZIP_DEFLATED,compresslevel=4) as z:
        for folder in targets:
            for p in sorted(folder.rglob('*')):
                if not p.is_file():continue
                assert p.resolve().is_relative_to(folder.resolve()) and not p.is_symlink()
                rel=db.reference(p); h=db.sha(p)
                loose_files[rel]=dict(sha256=h,bytes=p.stat().st_size,root=db.reference(folder))
                if folder in directories:
                    zr.write(p,rel)
                    entries[rel]=dict(sha256=h,archive=previous_returns.name,member=rel)
                elif p.suffix.lower()=='.zip':
                    with ZipFile(p) as old:
                        assert old.testzip() is None
                        members=[x for x in old.infolist() if not x.is_dir()]
                        assert len(members)==len({m.filename for m in members})
                        for m in members:
                            data=old.read(m)
                            remember(rel+'!/'+m.filename,data,z)
                        entries[rel]=dict(sha256=h,zip_members=len(members),method='repack_verified_members')
                elif h in known_copies:
                    entries[rel]=dict(sha256=h,**known_copies[h])
                else:
                    remember(rel,p.read_bytes(),z,h)
    with ZipFile(previous_returns) as zr, ZipFile(recoverables) as z:
        assert zr.testzip() is None and z.testzip() is None
        checked=set()
        for row in entries.values():
            if 'archive' not in row:continue
            key=(row['archive'],row['member'])
            if key not in checked:
                data=(zr if row['archive']==previous_returns.name else z).read(row['member'])
                assert digest(data)==row['sha256']
                checked.add(key)
        assert len(zr.namelist())==sum(1 for row in entries.values() if row.get('archive')==previous_returns.name)
    db.write_json(ARCH/'path_index.json',entries)
    db.write_json(ARCH/'cleanup_plan.json',dict(roots=[db.reference(p) for p in targets],files=loose_files,
                  loose_bytes=sum(x['bytes'] for x in loose_files.values()),reference_images=len(known_copies),
                  recovery_entries=len(entries),archived_returns=sum(
                      r.get('archive')==previous_returns.name for r in entries.values())))
    print('Archive verified. Files queued:',len(loose_files),'bytes:',sum(x['bytes'] for x in loose_files.values()))


if __name__=='__main__':
    archive()

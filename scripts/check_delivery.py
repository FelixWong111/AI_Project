"""Verify current release assets and frozen dataset bytes without inference."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.model_registry import PRODUCTION_MODELS,resolve

def main():
    cfg=json.loads((ROOT/'config/p07.json').read_text(encoding='utf-8'))
    for model in PRODUCTION_MODELS:
        settings,files=resolve(model,cfg)
        print(model,'registry verified:',len(files),'files')
    data=ROOT/'datasets/mechanical_components_v2/stage3_final'
    frozen=json.loads((data/'freeze.json').read_text(encoding='utf-8'))
    for name,expected in frozen['files_sha256'].items():
        p=ROOT/name
        with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected:raise ValueError('Frozen dataset SHA mismatch: '+name)
    from scripts.stage3.unet.train import load_rows
    ds=ROOT/'data/stage3/unet/dataset_v002';split=ds/'splits/split_v002'
    for part,n in [('train',127),('val',20)]:
        rows=load_rows(ds,split,part)
        assert len(rows)==n,(part,len(rows))
        from src.stage3.unet.dataset import prepare
        for row in rows:prepare(row,{'side':192,'padding':.18})
        print('U-Net',part,n,'source images/ROI masks verified')
    print('Final38 frozen input hashes verified; no model inference or camera test performed.')

if __name__=='__main__':main()

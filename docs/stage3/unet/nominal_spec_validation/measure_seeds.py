"""Measure additional frozen C seeds on the exact same size-development ROIs."""
import argparse
from pathlib import Path
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, sha, save
from scripts.stage3.unet.evaluate_system_ablation import SETTINGS, protect
from scripts.stage3.unet.train import load_checkpoint
from scripts.stage3.unet.v002_evaluate import validate_provenance
from src.improvements.unet_system_ablation import BOX, SystemAblation, Timing, analyze_masks
from src.models.baseline1.features import load_image_bgr
from src.p07_bridge import load_backend

OUT = ROOT/'outputs/stage3/unet/nominal_spec_validation'
INTERVAL = ROOT/'outputs/stage3/unet/interval_feasibility/20261206T065511406031Z'
RUNS = ROOT/'outputs/stage3/unet/runs'
ARCH = RUNS/'v002_resnet18_pretrained'


def run(out):
    out.mkdir(parents=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    settings = load(SETTINGS)
    assets = protect(ROOT/settings['checkpoint'])
    native = load_backend('real','baseline3',load(ROOT/'config/p07.json')).native
    dev = load(INTERVAL/'development.json')
    hashes = {}
    configs = {}
    for seed in (42,123,3407):
        path = ARCH/f'seed_{seed}/best.pt'
        published = load(RUNS/f'v002_comparison/evaluations/C_{seed}/summary.json')
        configs[str(seed)] = published['training']['config']
        hashes[str(seed)] = sha(path)
        assert hashes[str(seed)] == published['checkpoint_sha256']
        if seed == 123:
            assert hashes[str(seed)] == settings['checkpoint_sha256']
            continue
        study = SystemAblation.__new__(SystemAblation)
        study.device = torch.device(settings['device'])
        study.model, checkpoint = load_checkpoint(path,study.device)
        validate_provenance(checkpoint)
        study.config = checkpoint['config']
        assert study.config['seed'] == seed and study.config['encoder'] == 'resnet18'
        study.model.eval()
        values = {}
        for r in dev:
            cid = r['family']
            if cid == 4:
                continue
            name = r['image_id']
            if not r['box']:
                values[name] = dict(status='UNMEASURABLE',reason=r['roi_route'],dimensions={})
                continue
            p = (ROOT/r['image_path']).resolve()
            assert p.parent == ROOT/'datasets/mechanical_components_v2/size_special/development'
            frame = load_image_bgr(str(p))
            assert list(frame.shape[1::-1]) == native.calibration['frame_size']
            obj = dict(zip(BOX,r['box']),class_id=cid,detection_id=0)
            masks, = study.predict_masks(frame,[obj],Timing())
            family = '5' if cid == 5 else '1'
            result = analyze_masks(*masks,obj,native.calibration['px_per_mm'],settings,
                                   native.selection['selected'][family]['parameters'],True)
            values[name] = result.measurement or dict(status='UNMEASURABLE',reason=result.size_reason,dimensions={})
        save(out/f'seed_{seed}_development.json',values)
        print(seed,len(values),sum(v['status']=='MEASURED_CANDIDATE' for v in values.values()),flush=True)
        del checkpoint,study
    assert assets == protect(ROOT/settings['checkpoint'])
    assert all(sha(ARCH/f'seed_{k}/best.pt')==v for k,v in hashes.items())
    save(out/'provenance.json',dict(checkpoint_sha256=hashes,model='ResNet18 ImageNet C',
        frozen_assets=assets, scale_px_per_mm=native.calibration['px_per_mm'],
        device=torch.cuda.get_device_name(), software=dict(torch=str(torch.__version__),opencv=cv2.__version__),
        dataset='dataset_v002',fit='NOT_FIT',stage3_reserved='NOT_ACCESSED',
        checkpoint_configs=configs, evidence_settings=settings,
        old_measurements={s:sha(INTERVAL/(s+'.json')) for s in ('development','retained_scene_validation')},
        seeds_measured_on='size-special development only; identical cached boxes including historical foreground route'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    a = parser.parse_args()
    assert a.run_id.isascii() and a.run_id.replace('-','').isalnum()
    run(OUT/a.run_id)

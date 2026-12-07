"""Freeze five existing candidates before inspecting Reserved90 ground truth."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UNET = HERE.parent
SEALED = ROOT / 'data/sealed/mechanical_components_v2_legacy'
DATA = ROOT / 'datasets/mechanical_components_v2'
SEMANTIC = UNET / 'semantic_background_subtraction'
BASE = SEMANTIC / 'results/semantic-20261207'
HISTORY = BASE / 'val80'
FROZEN = SEALED / 'audit/freeze_20261126.json'
ORDERS = SEALED / 'configs/expected_counts_stage3_test.json'
GT = SEALED / 'evaluation/stage3'
MEMBERS = SEALED / 'splits/stage3_test.txt'
RELEASE = ROOT / 'models/release/baseline3'
SETTINGS = ROOT / 'config/improvements/unet_system_ablation.json'
QC = UNET / 'quality_gate_calibration/results/calibrated-20261206/freeze.json'
H3 = UNET / 'inner_hole_optimization/results/holes-20261206/freeze.json'
NAMES = {'A': 'Frozen Baseline3 v2', 'B': 'H3', 'C': 'H3 + P1', 'D': 'H3 + P2', 'E': 'H3 + P3'}
PREVIOUS = dict(zip(NAMES, ('A', 'B', 'C1', 'C2', 'C3'), strict=True))
REFERENCE = dict.fromkeys('12345', 1)
sys.path.insert(0, str(ROOT))

from scripts.stage3.evaluate_geometry_oracle import load, read_csv, save, sha, write_csv


def key(path):
    return path.relative_to(ROOT).as_posix()


def old_location(path):
    return SEALED / Path(path).relative_to('data/mechanical_components_v2')


def reserved_images():
    paths = [old_location(x) for x in MEMBERS.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    folder = (SEALED / 'yolo/images/test').resolve()
    assert len(paths) == len(set(paths)) and all(p.parent.resolve() == folder for p in paths)
    assert set(paths) == {p for p in folder.glob('*') if p.is_file()}
    return paths


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def verify_files(expected):
    failures = [p for p, digest in expected.items() if not (ROOT / p).is_file() or sha(ROOT / p) != digest]
    if failures:
        raise ValueError(f'Frozen input missing or changed: {failures}')


def freeze(out):
    """Read candidate receipts and file bytes for hashing. Parse no reserved labels."""
    old = load(BASE / 'freeze.json')
    receipt = load(HISTORY / 'receipt.json')
    assert receipt['freeze_sha256'] == sha(BASE / 'freeze.json')
    assert receipt['protected'] and receipt['exact_cached_foreground'] and receipt['reserved'] == 'NOT_ACCESSED'
    verify_files(old['input_sha256'] | old['protected'])
    historical = {r['variant']: r for r in read_csv(HISTORY / 'system_regression.csv')}
    scores = {k: float(historical[v]['accuracy']) for k, v in PREVIOUS.items()}
    assert scores == dict(zip(NAMES, (.7875, .8375, .85, .8375, .8375), strict=True))
    rows = read_csv(HISTORY / 'per_image_results.csv')
    for k, v in PREVIOUS.items():
        selected = [r for r in rows if r['variant'] == v]
        assert len({r['image_id'] for r in selected}) == len(selected) == 80
        assert sum(r['final'] == r['truth'] for r in selected) / 80 == scores[k]
    detector, calibration, size, c5 = (load(RELEASE / name) for name in
                                       ('detector.json', 'calibration.json', 'size.json', 'selection.json'))
    h3, qc, settings = load(H3), load(QC), load(SETTINGS)
    assert h3['selected'] == 'H3' and h3['parameters']['H3'] == ['hi', .5, False]
    assert old['design']['radius'] == 2 and old['design']['strategy'] == 'gain'
    paths = [*reserved_images(), *sorted((SEALED / 'splits').glob('stage3*')), ORDERS, FROZEN,
             SEALED / 'ground_truth_images.csv', SEALED / 'ground_truth_objects.csv',
             SEALED / 'manifests/dataset_manifest.csv', SEALED / 'audit/image_inventory.json',
             SEALED / 'audit/duplicates.json', SEALED / 'audit/old_image_hashes.csv',
             SEALED / 'audit/evaluation_state_20261126.json', SEALED / 'audit/human_confirmation_20261126.json',
             SEALED / 'configs/class_mapping.json', SEALED / 'configs/stage3_evaluation.json',
             *sorted(GT.glob('*.csv')), DATA / 'manifests/provenance.csv']
    paths += [SEALED / 'yolo/labels/test' / p.with_suffix('.txt').name for p in reserved_images()]
    sources = [HERE / 'audit.py', HERE / 'compare.py', SEMANTIC / 'experiment.py', SEMANTIC / 'semantic.py',
               BASE / 'freeze.json', SETTINGS, QC, H3, HISTORY / 'receipt.json', HISTORY / 'system_regression.csv',
               HISTORY / 'per_image_results.csv', HISTORY / 'trace.jsonl', ROOT / 'config/inspection.json',
               ROOT / 'src/work_orders.py', ROOT / 'src/models/baseline1/features.py', ROOT / size['foreground']['background_path'],
               ROOT / 'scripts/stage3/unet/evaluate_system_ablation.py', ROOT / 'scripts/stage3/evaluate_geometry_oracle.py',
               ROOT / 'src/improvements/unet_system_ablation.py']
    for part in ('residual_explanation', 'inner_hole_optimization', 'geometry_assisted_recovery',
                 'quality_gate_calibration', 'washer_interval_optimization'):
        sources.extend(sorted((UNET / part / 'scripts').glob('*.py')))
    for part in (ROOT / 'src/models/baseline3', ROOT / 'src/stage3/unet'):
        sources.extend(sorted(part.glob('*.py')))
    for version in ('dataset_v001', 'dataset_v002'):
        folder = ROOT / 'data/stage3/unet' / version
        sources.extend(p for p in folder.rglob('*') if p.suffix.lower() in ('.json', '.csv', '.md', '.txt'))
    hashes = old['protected'] | old['input_sha256'] | {key(p): sha(p) for p in dict.fromkeys(sources)}
    probes = ('No auxiliary inference', 'H3 shape and geometry checks', 'Whole accepted aperture',
              'Accepted aperture eroded by radius 2 on 756×1008 grid',
              'Same accepted aperture with local gain from clean background outside all boxes and frozen foreground')
    flows = ['Shared decoded BGR → YOLO → native v2 geometry/scale/foreground/decision']
    flows += ['Shared decoded BGR → YOLO → native v2 → H3 only on eligible REVIEW']
    flows += [f'{flows[1]} → {p} → original foreground and business rejudge' for p in probes[2:]]
    configs = [key(RELEASE / n) for n in ('detector.json', 'size.json', 'selection.json', 'calibration.json')]
    data_hashes = {key(p): sha(p) for p in dict.fromkeys(paths)}
    doc = dict(frozen_at=datetime.now().astimezone().isoformat(), parsed_reserved_labels=False,
               test_run_before_freeze=False, git_commit=git('rev-parse', 'HEAD'), git_branch=git('branch', '--show-current'),
               working_tree=git('status', '--short'), val80_history_accuracy=scores,
               val80_preflight='Prior live replay receipt and all 400 automatic historical predictions independently rechecked. Freeze, implementation and weight hashes match.',
               val80_fresh_replay_required=True, artifact_status='Tracked baseline plus hashed local Stage 3 experiment sources',
               schemes=[dict(scheme_id=k, name=NAMES[k], git_commit=git('rev-parse','HEAD'),
                    configs=configs + ([] if k == 'A' else list(map(key, (SETTINGS, QC, H3, BASE / 'freeze.json')))),
                    weights=[detector['weights']] + ([] if k == 'A' else [settings['checkpoint']]),
                    implementation=['src/models/baseline3/size_repaired.py'] + ([] if k == 'A' else [key(SEMANTIC / 'experiment.py')])
                         + ([key(SEMANTIC / 'semantic.py')] if k in 'CDE' else []),
                    run_rule=p, inference_flow=f) for k, p, f in zip(NAMES, probes, flows, strict=True)],
               detector=detector, size_config=size, selection=c5,
               calibration={k: calibration[k] for k in ('frame_size','px_per_mm','capture_geometry_id','status','selected_model')},
               foreground_grid=[756,1008], native_minimum_support_ratio=.03,
               h3=dict(outer_size=192, hole_size=256, parameters=h3['parameters']['H3'],
                       inner_gate=h3['inner_gate'], shape_limits=qc['limits'],
                       c5_offsets=qc['old_geometry']['offsets'], runtime=settings),
               semantic_design=old['design'], expected_counts=REFERENCE, non_catalogue_expected=0,
               hard_rules=['Original PASS/FAIL locked', 'Any ID0 or work order count mismatch FAIL',
                           'Keep native size and metal support requirements', 'Retain connected components and pre-existing lineage'],
               preprocessing='PIL EXIF transpose and RGB conversion, contiguous OpenCV BGR, no external resizing, YOLO internal imgsz=640',
               latency=dict(warmup=['A001.jpg','A002.jpg'], calibration='offline decoded-frame; sync CUDA',
                            comparison='B–E all use the same parity-verified same-frame H3 cache timing'),
               hashes=hashes, data_hashes=data_hashes, protocol_status='LOCKED_BEFORE_RESERVED_TRUTH_PARSE')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'frozen_candidate_manifest.json').open('x', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(f'Candidate freeze written, {len(hashes)} protected files, {len(data_hashes)} Reserved input files.', flush=True)


def validate_lock(out):
    frozen = load(out / 'frozen_candidate_manifest.json')
    verify_files(frozen['hashes'] | frozen['data_hashes'])
    return frozen


if __name__ == '__main__':
    freeze(HERE)

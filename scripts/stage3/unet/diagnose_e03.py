"""Reproduce the E03/g5 shaft error without changing any acceptance rules."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.stage3.evaluate_geometry_oracle import load, save, sha
from scripts.stage3.oracle_contours import DEFAULT_PARAMETERS, measure, sections
from scripts.stage3.unet.evaluate_system_ablation import OUTPUT, SETTINGS, VAL
from scripts.stage3.unet.train import load_checkpoint, load_rows
from scripts.stage3.unet.v002_evaluate import OUT, largest_outline, prepare_targets
from src.models.baseline1.features import load_image_bgr
from src.stage3.unet import annotations as db
from src.stage3.unet.dataset import normalized
from src.stage3.unet.model import masks_from_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUTPUT or not (run/'experiment.json').is_file():
        parser.error('Use an existing system ablation run')
    dataset = ROOT/db.CURRENT_DATASET
    val_rows = load_rows(dataset, db.dataset_split(dataset), 'val')
    target, = (r for r in val_rows if r['instance_id'] == 'E03.jpg#5')
    key, name = target['instance_id'], target['image_id']
    path = ROOT/target['original_image_path']
    assert path.resolve().parent == (VAL.parent/'train/images').resolve()
    with Image.open(path) as src:
        original = src.convert('RGB')
    assert np.array_equal(np.asarray(original), load_image_bgr(str(path))[:, :, ::-1])
    detected = load(OUT/'frozen_yolo.json')['matching'][key]
    assert detected['raw_detector_class_id'] == 0
    settings = load(SETTINGS)
    checkpoint = ROOT/settings['checkpoint']
    assert sha(checkpoint) == settings['checkpoint_sha256']
    model, state = load_checkpoint(checkpoint, settings['device'])
    model.eval()
    cfg = state['config']
    same_image = [r for r in val_rows if r['image_id'] == name]
    roi, image, _, first, second, truth, position, origin, neighbors = prepare_targets(
        same_image, {name: original}, cfg, {key: detected['box']})[key]
    with torch.inference_mode():
        logits = model(normalized(image)[None].to(settings['device']))
        binary = masks_from_logits(logits, cfg['threshold'])[0].cpu().numpy()
        probability = logits.sigmoid()[0, second].cpu().numpy()
    masks = []
    for i in (first, second):
        mask = np.zeros_like(truth[0])
        mask[position] = roi.unletterbox(binary[i])
        masks.append(mask)
    gt_outer, gt_shaft = [largest_outline(x)[0]+origin for x in truth]
    pr_outer, pr_shaft = [largest_outline(x)[0]+origin for x in masks]
    gt, _ = measure(gt_outer, gt_shaft, [1., 1.], False, {})
    pred, _ = measure(pr_outer, pr_shaft, [1., 1.], False, {})
    gd, pd = gt['dimensions'], pred['dimensions']
    line = lambda m: np.asarray(m['underhead_length']['line_xy'])
    gt_line, pr_line = line(gd), line(pd)
    u = (gt_line[1]-gt_line[0])/np.linalg.norm(gt_line[1]-gt_line[0])
    v = np.array([-u[1], u[0]])
    gt_coordinates = (gt_shaft-gt_line[0])@np.column_stack((u, v))
    pr_coordinates = (pr_shaft-gt_line[0])@np.column_stack((u, v))
    lo, hi = gt_coordinates[:, 0].min(), gt_coordinates[:, 0].max()
    axial = lo + (hi-lo)*np.linspace(.25, .78, 80)
    widths = [(float(x), float(g[1]-g[0]), float(p[1]-p[0]))
              for x, g, p in zip(axial, sections(gt_coordinates, axial), sections(pr_coordinates, axial))
              if len(g) == len(p) == 2]
    fp = masks[1].astype(bool) & ~truth[1].astype(bool)
    fn = truth[1].astype(bool) & ~masks[1].astype(bool)
    head = truth[0].astype(bool) & ~truth[1].astype(bool)
    error = {k: pd[k]['pixels']-gd[k]['pixels'] for k in pd}
    saved = next(r for r in load(OUT/'evaluations/C_123/predicted_box_geometry.json') if r['instance_id'] == key)
    for name, value in error.items():
        np.testing.assert_allclose(value, saved['signed_errors'][name], atol=.02)
    check_points = np.concatenate([gt_outer, gt_shaft, pr_outer, pr_shaft])
    roundtrip = float(np.abs(roi.inverse(roi.project(check_points))-check_points).max())
    output = run/'E03_g5'
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Preserve the completed diagnosis in {output}')
    save(output/'diagnosis.json', dict(
        instance=key, detector=detected, roi=vars(roi), coordinate_roundtrip_error_px=roundtrip,
        quantization_px_per_grid_pixel=[roi.width/roi.dw, roi.height/roi.dh],
        mask_false_positive_px=int(fp.sum()), mask_false_negative_px=int(fn.sum()),
        fp_on_true_head_px=int((fp & head).sum()), fp_on_annotated_neighbors_px=int((fp & neighbors.astype(bool)).sum()),
        predicted_minus_manual_px=error, axial_endpoint_offset_px=((pr_line-gt_line)@u).tolist(),
        aligned_section_widths_px=widths, manual=gt, candidate=pred,
        geometry_gate=dict(max_spread=.30, minimum_sections=60,
                           measured_sections=len(pred['diagnostics']['diameters_mm']),
                           min_head_extension_px=4, settings=DEFAULT_PARAMETERS),
        evaluation_scale='unit scale for pixel diagnosis', deployed_replacement='SKIPPED_YOLO_ID0'))
    diagnostic_image(output, original, origin, truth, masks, fp, fn, head, gt, pred, probability, binary[second])


def diagnostic_image(output, original, origin, truth, masks, fp, fn, head, gt, pred, probability, shaft):
    left, top = origin
    height, width = truth[0].shape
    crop = np.asarray(original.crop((left, top, left+width, top+height))).copy()
    outline = crop.copy()
    for region, color in [(fp & ~head, (255, 128, 35)), (fp & head, (255, 45, 55)), (fn, (30, 130, 255))]:
        outline[region] = (.30*outline[region] + .70*np.asarray(color)).astype(np.uint8)
    for parsed, color in [(gt, (30, 245, 132)), (pred, (255, 193, 40))]:
        for d in parsed['dimensions'].values():
            a, b = np.rint(np.asarray(d['line_xy'])-origin).astype(int)
            cv2.line(outline, tuple(a), tuple(b), color, 3)
            for point in (a, b):
                cv2.circle(outline, tuple(point), 6, color, -1)
    for mask, color in [(truth[1], (30, 245, 132)), (masks[1], (255, 193, 40))]:
        points, _ = largest_outline(mask)
        cv2.polylines(outline, [points.astype(np.int32)], True, color, 2, cv2.LINE_AA)
    Image.fromarray(outline).save(output/'original_pixel_overlay.png')
    Image.fromarray(shaft.astype(np.uint8)*255).save(output/'network_shaft_mask.png')
    Image.fromarray(np.rint(probability*255).astype(np.uint8)).save(output/'network_shaft_probability.png')


if __name__ == '__main__':
    main()

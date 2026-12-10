"""Run the frozen v2 and H3+P1 systems on the default Stage 3 evaluation roster."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

from build_stage3_final import FINAL, POOL, ROOT, VERSION, load, read, relative, save, sha

sys.path.insert(0, str(POOL))
import run as frozen
from src.work_orders import load_cases


def score(target, trace):
    imgs, objs = frozen.source_truth(FINAL)
    assert set(imgs) == {r["image_id"] for r in trace}
    image_metrics, object_metrics, count_metrics, details = [], [], [], []
    for scope in ("overall", "normal", "crowded", "edge"):
        subset = [r for r in trace if scope == "overall" or imgs[r["image_id"]]["condition"] == scope]
        for model in ("A", "C"):
            summary, objects, counts, cases = frozen.stats(subset, imgs, objs, model, scope)
            decided = summary["images"] - summary["review"] - summary["error"]
            summary["coverage"] = frozen.ratio(decided, summary["images"])
            summary["decided_accuracy"] = frozen.ratio(summary["correct_pass"] + summary["correct_fail"], decided)
            id0 = next(r for r in objects if r["class_id"] == "0")
            summary.update(id0_class_matched_tp=id0["tp"], id0_class_matched_fp=id0["fp"], id0_class_matched_fn=id0["fn"])
            summary["id0_class_agnostic_then_check_localized"] = summary.pop("id0_localized")
            summary["id0_class_agnostic_then_check_rejected"] = summary.pop("id0_rejected")
            image_metrics.append(summary)
            object_metrics.extend(objects)
            count_metrics.append(counts)
            if scope == "overall":
                details.extend(cases)

    pairs = []
    for r in trace:
        name = r["image_id"]
        ref, imp = (r["outcomes"][model] for model in ("A", "C"))
        truth = imgs[name]["ground_truth_label"]
        box_keys = ("detection_id", "class_id", "xmin", "ymin", "xmax", "ymax", "score")
        def boxes(result):
            return [tuple(o[k] for k in box_keys) for o in result["objects"]]
        def geometry(result):
            return {o["detection_id"]: o.get("size_evidence") for o in result["objects"]}
        prior, after = geometry(ref), geometry(imp)
        changed = sorted(k for k in prior.keys() | after.keys() if prior.get(k) != after.get(k))
        pairs.append(dict(image_id=name, scene_id=imgs[name]["scene_id"], condition=imgs[name]["condition"], truth=truth,
                          reference=ref["final"], improved=imp["final"], reference_correct=ref["final"] == truth,
                          improved_correct=imp["final"] == truth, boxes_changed=boxes(ref) != boxes(imp),
                          counts_changed=ref["observed_counts"] != imp["observed_counts"], h3_events=r["events"],
                          h3_takeover=bool(changed), p1_called=imp["semantic_ms"] > 0, p1_removed_px=imp["residual_excluded"],
                          reference_residual=ref["residual_remaining"], improved_residual=imp["residual_remaining"],
                          reference_reasons=ref["reasons"] + ref["failures"], improved_reasons=imp["reasons"] + imp["failures"],
                          reference_geometry={k: prior.get(k) for k in changed},
                          improved_geometry={k: after.get(k) for k in changed}))
    for name, table in (("metrics_summary.csv", image_metrics), ("object_metrics.csv", object_metrics),
                        ("counting_metrics.csv", count_metrics), ("per_image_results.csv", details), ("paired_cases.csv", pairs)):
        frozen.write_csv(target / name, [frozen.compact(r) for r in table])

    for model, folder in (("A", "reference"), ("C", "improved")):
        raw = target / folder
        raw.mkdir()
        images, objects, counts = [], [], []
        for r in trace:
            name = r["image_id"]
            p = r["outcomes"][model]
            status = p["final"]
            images.append(dict(image_id=name, status=status, predicted_label=status if status in ("PASS", "FAIL") else "",
                               processing_ms=p["processing_ms"]))
            for o in p["objects"]:
                obj = {k: o.get(k) for k in ("detection_id", "class_id", "xmin", "ymin", "xmax", "ymax", "score")}
                objects.append(dict(image_id=name) | obj)
            for k in frozen.CLASSES:
                expected = frozen.REFERENCE.get(k, 0)
                actual = p["observed_counts"][k]
                counts.append(dict(image_id=name, class_id=k, expected_count=expected, observed_count=actual,
                                   difference=actual - expected))
        for name, table in (("images.csv", images), ("objects.csv", objects), ("counts.csv", counts)):
            frozen.write_csv(raw / name, table)

    for i in range(0, len(image_metrics), 2):
        ref, imp = image_metrics[i:i+2]
        print(f"{ref['dataset']}: n={ref['images']} A={ref['accuracy']:.2%} C={imp['accuracy']:.2%}", flush=True)
    print("Changed states:", [(p["image_id"], p["reference"], p["improved"]) for p in pairs
                              if p["reference"] != p["improved"]], flush=True)
    return pairs


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/stage3/stage3_final" / stamp)
    parser.add_argument("--check-data-only", action="store_true",
                        help="Verify frozen files, Ground Truth, work orders and model receipts without loading models.")
    args = parser.parse_args()

    freeze_path = FINAL / "freeze.json"
    dataset = load(freeze_path)
    assert dataset["version"] == VERSION and not dataset["model_predictions_accessed"]
    assert dataset["expected_counts"] == frozen.REFERENCE and dataset["expected_id0"] == 0
    frozen.verify_files(dataset["files_sha256"])
    roster = read(FINAL / "stage3_manifest.csv")
    counts = {r["image_id"]: r["expected_counts"] for r in load_cases(FINAL / "expected_counts.json")}
    assert len(roster) == len(counts) == 38
    assert {r["image_id"] for r in roster} == set(counts) and all(c == frozen.REFERENCE for c in counts.values())
    inventory = [(r["image_id"], ROOT / r["image_path"], r["sha256"]) for r in roster]
    imgs, objs = frozen.source_truth(FINAL)
    assert imgs.keys() == counts.keys() == objs.keys()
    assert sum(map(len, objs.values())) == 188
    assert all(path == FINAL / "images" / name for name, path, _ in inventory)
    assert all(imgs[r["image_id"]]["ground_truth_label"] == r["ground_truth"] and
               imgs[r["image_id"]]["image_path"] == r["image_path"] for r in roster)
    manifests = [POOL / f"frozen_{v}_manifest.json" for v in ("reference", "improved")]
    reference, improved = map(load, manifests)
    assert reference["scheme"] == "A" and improved["scheme"] == "C" and reference["hashes"] == improved["hashes"]
    frozen.verify_files(reference["hashes"])
    if args.check_data_only:
        print(f"Stage3 Final38 verified: {len(imgs)} images, {sum(map(len, objs.values()))} GT boxes, "
              "fixed work orders, Baseline3 v2 and H3+P1 receipts. No inference.")
        return
    target = args.output
    target.mkdir(parents=True, exist_ok=False)
    provenance = dict(dataset=relative(FINAL), dataset_version=VERSION, dataset_freeze_sha256=sha(freeze_path),
                      scope=dataset["scope"], model_manifests={relative(p): sha(p) for p in manifests},
                      eval_script_sha256=sha(Path(__file__)), git_commit=frozen.git("rev-parse", "HEAD"),
                      expected_counts=frozen.REFERENCE, expected_id0=0, iou=0.5,
                      command=subprocess_command(), running=True)
    save(target / "run_config.json", provenance)
    trace = frozen.replay("Stage3 Final38", inventory, frozen.engine(), ["A", "C"], target / "inference_trace.jsonl")
    assert len(trace) == 38
    pairs = score(target, trace)
    frozen.verify_files(dataset["files_sha256"] | reference["hashes"])
    assert sha(freeze_path) == provenance["dataset_freeze_sha256"]
    save(target / "execution_receipt.json", provenance | dict(running=False, images=len(trace),
         changed_cases=[r["image_id"] for r in pairs if r["reference"] != r["improved"]],
         h3_trigger_images=sum(bool(r["h3_events"]) for r in pairs), h3_takeover_images=sum(r["h3_takeover"] for r in pairs),
         p1_trigger_images=sum(r["p1_called"] for r in pairs),
         gpu=frozen.torch.cuda.get_device_name(), torch=frozen.torch.__version__, python=sys.version.split()[0],
         paired_peak_rss_mib=max(r["rss_bytes"] for r in trace)/2**20,
         paired_peak_cuda_mib=max(r["gpu_peak_allocated_bytes"] for r in trace)/2**20))
    print("Results:", target)


def subprocess_command():
    import subprocess
    return subprocess.list2cmdline([sys.executable, "-B", *sys.argv])


if __name__ == "__main__":
    main()

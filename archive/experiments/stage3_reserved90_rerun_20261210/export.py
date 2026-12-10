"""Export P08 tables and overlays from the fresh paired inference trace."""
from collections import Counter
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from run import HERE, ROOT, CLASSES, assignment, load, read_csv, sha, source_truth, write_csv


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def overlay(file, source, targets, case, trace):
    image = Image.open(ROOT / source).convert("RGB")
    width, height = image.size
    image.thumbnail((560, 540))
    panel = Image.new("RGB", (image.width * 3, image.height + 48), "#17202a")
    draw = ImageDraw.Draw(panel)
    for i, (title, boxes) in enumerate((
        ("Ground truth " + case["truth"], targets),
        ("Reference " + case["reference"], trace["outcomes"]["A"]["objects"]),
        ("Improved " + case["improved"], trace["outcomes"]["C"]["objects"]),
    )):
        offset = i * image.width
        panel.paste(image, (offset, 48))
        draw.text((offset + 8, 25), title, fill="white")
        for obj in boxes:
            x0, y0, x1, y1 = (float(obj[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
            rect = (offset + x0 * image.width / width, 48 + y0 * image.height / height,
                    offset + x1 * image.width / width, 48 + y1 * image.height / height)
            color = "#ff7675" if int(obj["class_id"]) == 0 else "#55ffff"
            draw.rectangle(rect, outline=color, width=2)
            draw.text(rect[:2], "ID" + str(obj["class_id"]), fill=color, stroke_width=2, stroke_fill="black")
    draw.text((8, 6), case["image_id"] + " / " + case["condition"], fill="white")
    panel.save(file, quality=92)


def main():
    receipt = load(HERE / "execution_receipt.json")
    imgs, targets = source_truth(HERE)
    roster = {r["image_id"]: r for r in read_csv(HERE / "stage3_manifest.csv")}
    trace = {r["image_id"]: r for r in map(json.loads, (HERE / "stage3_inference_trace.jsonl").read_text(encoding="utf-8").splitlines())}
    assert len(trace) == len(roster) == len(imgs) == receipt["frames"] == 90
    assert trace.keys() == imgs.keys() == roster.keys()
    assert receipt["selected"] == "C"
    paired, exports, class0_confusions = [], {m: ([], [], []) for m in ("A", "C")}, Counter()
    for name, row in trace.items():
        meta = roster[name]
        truth = imgs[name]["ground_truth_label"]
        assert truth == meta["ground_truth"]
        gt = Counter(str(o["class_id"]) for o in targets[name])
        assert (truth == "PASS") == (gt["0"] == 0 and all(gt[k] == 1 for k in "12345"))
        assert all(meta["expected_ID" + k] == "1" for k in "12345")
        a, c = (row["outcomes"][m] for m in exports)
        measurements = lambda p: {o["detection_id"]: o.get("size_evidence") for o in p["objects"]}
        def detections(p):
            return [tuple(o[k] for k in ("detection_id", "class_id", "xmin", "ymin", "xmax", "ymax", "score")) for o in p["objects"]]
        changes = [k for k in measurements(c) if measurements(a).get(k) != measurements(c)[k]]
        events = row["events"]
        common = dict(image_id=name, scene_id=meta["scene_id"], condition=meta["condition"])
        paired.append(common | dict(truth=truth, reference=a["final"], improved=c["final"],
            changed=a["final"] != c["final"], boxes_changed=detections(a) != detections(c),
            counts_changed=a["observed_counts"] != c["observed_counts"],
            h3_events=compact(events), changed_geometry_ids=compact(changes), p1_called=c["semantic_ms"] > 0,
            p1_removed_pixels=c["residual_excluded"], reference_residual=a["residual_remaining"],
            improved_residual=c["residual_remaining"], reference_reasons=compact(a["reasons"] + a["failures"]),
            improved_reasons=compact(c["reasons"] + c["failures"]),
            reference_geometry=compact({k: measurements(a).get(k) for k in changes}),
            improved_geometry=compact({k: measurements(c)[k] for k in changes})))
        for scheme, (images, objects, counts) in exports.items():
            p = row["outcomes"][scheme]
            images.append(common | dict(status=p["final"], predicted_label=p["final"] if p["final"] in ("PASS","FAIL") else "",
                processing_ms=p["processing_ms"], reasons=compact(p["reasons"]), failures=compact(p["failures"]),
                calibration_compatible=p["calibration_compatible"]))
            for obj in p["objects"]:
                fields = ("detection_id", "class_id", "xmin", "ymin", "xmax", "ymax", "score", "detector_class_id")
                objects.append({"image_id": name} | {key: obj.get(key) for key in fields})
            for k in CLASSES:
                expected = int(k != "0")
                measured = p["observed_counts"][k]
                counts.append(dict(image_id=name, class_id=k, observed_count=measured,
                    expected_count=expected, difference=measured - expected))
            id0 = [o for o in p["objects"] if o["class_id"] == 0]
            matched0 = assignment(id0, [o for o in targets[name] if str(o["class_id"]) == "0"])
            used = {v[0]["detection_id"] for v in matched0.values()}
            unmatched = [o for o in id0 if o["detection_id"] not in used]
            legal = [o for o in targets[name] if str(o["class_id"]) != "0"]
            class0_confusions[scheme] += len(assignment(unmatched, legal))

    write_csv(HERE / "paired_cases.csv", paired)
    for scheme, tables in exports.items():
        out = HERE / {"A": "reference", "C": "improved"}[scheme]
        out.mkdir(exist_ok=True)
        for name, table in zip(("images", "objects", "counts"), tables, strict=True):
            write_csv(out / (name + ".csv"), table)

    metrics = read_csv(HERE / "stage3_metrics.csv") + read_csv(HERE / "condition_comparison.csv")
    for m in metrics:
        result = [r for r in paired if m["dataset"] in ("overall", r["condition"])]
        col = "reference" if m["scheme"] == "A" else "improved"
        n = len(result)
        correct = sum(r["truth"] == r[col] for r in result)
        decided = sum(r[col] in ("PASS", "FAIL") for r in result)
        assert correct / n == float(m["accuracy"])
        assert decided + int(m["review"]) + int(m["error"]) == n
        scoped = [r for r in read_csv(HERE / "object_detection_metrics.csv")
                  if (r["dataset"], r["scheme"], r["class_id"]) == (m["dataset"], m["scheme"], "0")]
        assert len(scoped) == 1
        m["id0_class_matched_tp"] = scoped[0]["tp"]
        m["id0_class_matched_fn"] = scoped[0]["fn"]
        m["id0_class_matched_fp"] = scoped[0]["fp"]
        m["id0_class_agnostic_then_check_localized"] = m.pop("id0_localized")
        m["id0_class_agnostic_then_check_rejected"] = m.pop("id0_rejected")
        m.update(coverage=decided / n, decided_accuracy=correct / decided if decided else "")
    write_csv(HERE / "metrics_summary.csv", metrics)

    chosen = [r for r in paired if r["changed"]]
    for condition in ("crowded", "edge"):
        for status in ("FAIL", "REVIEW"):
            case = next((r for r in paired if r["condition"] == condition and r["improved"] == status
                         and r["truth"] != status), None)
            if case and case not in chosen:
                chosen.append(case)
    (HERE / "overlays").mkdir(exist_ok=True)
    for r in chosen:
        name = r["image_id"]
        overlay(HERE / "overlays" / (Path(name).stem + ".jpg"), roster[name]["image_path"], targets[name], r, trace[name])

    relative_weights = [p for p in load(HERE / "frozen_improved_manifest.json")["hashes"] if p.endswith(".pt")]
    summary = dict(git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        roster_sha256=sha(HERE / "stage3_manifest.csv"), source_audit_sha256=sha(HERE / "dataset_audit_receipt.json"),
        weight_sizes_bytes={p: (ROOT / p).stat().st_size for p in relative_weights}, opencv=cv2.__version__,
        class_support=dict(Counter(o["class_id"] for group in targets.values() for o in group)),
        conditions=dict(Counter(r["condition"] for r in paired)),
        id0_scenes=sum(any(str(o["class_id"]) == "0" for o in group) for group in targets.values()),
        legal_matched_as_ID0=dict(class0_confusions), changed_cases=[r["image_id"] for r in paired if r["changed"]],
        detection_changes=sum(r["boxes_changed"] for r in paired), count_changes=sum(r["counts_changed"] for r in paired),
        h3_triggered_images=sum(bool(r["events"]) for r in trace.values()),
        p1_called_images=sum(r["p1_called"] for r in paired), p1_removed_images=sum(r["p1_removed_pixels"] > 0 for r in paired),
        peak_rss_mib=max(r["rss_bytes"] for r in trace.values()) / 2**20,
        peak_cuda_allocated_mib=max(r["gpu_peak_allocated_bytes"] for r in trace.values()) / 2**20,
        peak_cuda_reserved_mib=max(r["gpu_peak_reserved_bytes"] for r in trace.values()) / 2**20,
        paired_cpu_ms_median=float(np.median([r["cpu_ms"] for r in trace.values()])))
    (HERE / "export_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

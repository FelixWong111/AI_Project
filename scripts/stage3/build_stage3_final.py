"""Build the fixed Stage 3 roster from original data and annotations only."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.work_orders import image_filename, reference_counts

DATA = ROOT / "datasets/mechanical_components_v2"
STAGE2 = DATA / "public/stage2_test"
POOL = ROOT / "docs/stage3/reference_improved"
FINAL = DATA / "stage3_final"
SEED = 42
VERSION = "stage3_final_v1_seed42"
STRATA = tuple((condition, label) for condition in ("crowded", "edge") for label in ("PASS", "FAIL"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def bounds(row):
    return tuple(float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))


def work_order_truth(counts, expected):
    return "PASS" if counts["0"] == 0 and all(counts[key] == value for key, value in expected.items()) else "FAIL"


def audit_pool():
    reference = reference_counts()
    assert reference == dict.fromkeys("12345", 1)
    annotation_ids = load(DATA / "manifests/class_mapping.json")["official_to_name"]
    by_name = {name: key for key, name in annotation_ids.items()}
    pool_inputs = [POOL / name for name in ("stage3_manifest.csv", "ground_truth_images.csv", "ground_truth_objects.csv")]
    receipt_path = POOL / "dataset_audit_receipt.json"
    receipt = load(receipt_path)
    assert receipt["status"] == "PASS_WITH_LIMITATIONS"
    assert all(sha(path) == receipt["output_hashes"][path.name] for path in pool_inputs)
    rows, imgs, objs = map(read, pool_inputs)
    by_image = {row["image_id"]: row for row in imgs}
    objects = defaultdict(list)
    for obj in objs:
        objects[obj["image_id"]].append(obj)
    assert len(rows) == len(imgs) == len(by_image)
    assert set(by_image) == set(objects) == {row["image_id"] for row in rows}
    for key in ("image_id", "scene_id", "scene_group_id", "sha256", "pixel_sha256"):
        assert len({row[key] for row in rows}) == len(rows) and all(row[key] for row in rows), key

    for row in rows:
        name = image_filename(row["image_id"])
        gt = by_image[name]
        assert all(row[key] == gt[key] for key in ("scene_id", "scene_group_id", "condition", "width", "height"))
        assert gt["annotation_status"] == "COMPLETE"
        assert all(int(row["expected_ID" + k]) == reference[k] for k in reference)
        image = ROOT / row["image_path"]
        annotation = ROOT / row["source_annotation"]
        assert sha(image) == row["sha256"] and sha(annotation) == row["annotation_sha256"], name
        labelme = load(annotation)
        width, height = int(row["width"]), int(row["height"])
        assert (labelme["imageWidth"], labelme["imageHeight"]) == (width, height), name
        rects = []
        for shape in labelme["shapes"]:
            assert shape["shape_type"] == "rectangle"
            (x1, y1), (x2, y2) = shape["points"]
            rects.append((by_name[shape["label"]], *map(float, (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))))
        ground_objects = objects[name]
        assert len({o["object_id"] for o in ground_objects}) == len(ground_objects), name
        assert Counter(rects) == Counter((o["class_id"], *bounds(o)) for o in ground_objects), name
        for obj in ground_objects:
            x1, y1, x2, y2 = bounds(obj)
            assert obj["ignore"] == "0" and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, name
        counts = Counter(o["class_id"] for o in ground_objects)
        assert work_order_truth(counts, reference) == row["ground_truth"] == gt["ground_truth_label"], name
        assert all(int(gt[annotation_ids[k] + "_count"]) == counts[k] for k in annotation_ids), name
    return rows, by_image, objects, pool_inputs + [receipt_path]


def main():
    if FINAL.exists():
        raise FileExistsError(f"Frozen dataset already exists: {FINAL}")
    rows, imgs, objs, inputs = audit_pool()
    expected = reference_counts()
    stage2_imgs, stage2_objs = (STAGE2 / name for name in ("ground_truth_images.csv", "ground_truth_objects.csv"))
    stage2_rows = read(stage2_imgs)
    counts = defaultdict(Counter)
    for row in read(stage2_objs):
        if row["ignore"] == "0":
            counts[row["image_id"]][row["class_id"]] += 1
    assert all(r["ground_truth_label"] == work_order_truth(counts[r["image_id"]], expected) for r in stage2_rows)
    assert len({r["scene_id"] for r in stage2_rows}) == len(stage2_rows)
    inputs += [stage2_imgs, stage2_objs, DATA / "manifests/class_mapping.json", ROOT / "config/inspection.json", Path(__file__)]
    stage2 = Counter((r["condition"], r["ground_truth_label"]) for r in stage2_rows)
    print("Stage 2:", dict(stage2), flush=True)

    normal = sorted((r for r in rows if r["condition"] == "normal"), key=lambda r: r["scene_id"])
    if Counter(r["ground_truth"] for r in normal) != {"PASS": 15, "FAIL": 15}:
        raise ValueError("Normal is not balanced as planned; no roster frozen.")
    rng = random.Random(SEED)
    selected = list(normal)
    sample = {}
    for condition, label in STRATA:
        group = sorted((r for r in rows if (r["condition"], r["ground_truth"]) == (condition, label)),
                       key=lambda r: r["scene_id"])
        picked = sorted(rng.sample(group, 2), key=lambda r: r["scene_id"])
        sample[f"{condition}:{label}"] = [r["scene_id"] for r in picked]
        selected.extend(picked)
    assert len(selected) == len({r["scene_id"] for r in selected}) == len({r["scene_group_id"] for r in selected}) == 38
    assert Counter(r["ground_truth"] for r in selected) == {"PASS": 19, "FAIL": 19}

    image_dir = FINAL / "images"
    annotation_dir = FINAL / "annotations"
    image_dir.mkdir(parents=True)
    annotation_dir.mkdir()
    manifest, truth_images, truth_objects, orders = [], [], [], []
    file_hashes = {}
    for row in selected:
        name = row["image_id"]
        img = image_dir / name
        ann = annotation_dir / Path(name).with_suffix(".json").name
        shutil.copyfile(ROOT / row["image_path"], img)
        labelme = load(ROOT / row["source_annotation"])
        assert not labelme.get("imageData"), f"Unexpected embedded image: {name}"
        labelme["imagePath"] = "../images/" + name
        save(ann, labelme)
        digest = sha(img)
        assert digest == row["sha256"]
        file_hashes.update({relative(img): digest, relative(ann): sha(ann)})
        paths = dict(image_path=relative(img), annotation_path=relative(ann))
        manifest.append(row | paths | dict(pool_image_path=row["image_path"], annotation_sha256=sha(ann),
                                           source_annotation_sha256=row["annotation_sha256"], dataset_version=VERSION))
        truth_images.append(imgs[name] | paths)
        truth_objects.extend(objs[name])
        orders.append(dict(image_id=name, expected_counts=expected))

    for name, data in (("stage3_manifest.csv", manifest), ("ground_truth_images.csv", truth_images),
                       ("ground_truth_objects.csv", truth_objects)):
        write(FINAL / name, data)
    save(FINAL / "expected_counts.json", orders)
    for name in ("stage3_manifest.csv", "ground_truth_images.csv", "ground_truth_objects.csv", "expected_counts.json"):
        file_hashes[relative(FINAL / name)] = sha(FINAL / name)
    distribution = lambda pairs: {f"{condition}:{label}": n for (condition, label), n in pairs.items()}
    freeze = dict(version=VERSION, frozen_at=datetime.now().astimezone().isoformat(), seed=SEED,
                  scope="RESTRATIFICATION_OF_PREVIOUSLY_UNBLINDED_RESERVED90",
                  algorithm="Keep all Normal. In crowded PASS, crowded FAIL, edge PASS, edge FAIL order, "
                            "sort by scene_id and use one Python Random(42) instance to sample two per stratum.",
                  stage2=distribution(stage2), pool=distribution(Counter((r["condition"], r["ground_truth"]) for r in rows)),
                  selected=distribution(Counter((r["condition"], r["ground_truth"]) for r in selected)),
                  sampled_scene_ids=sample, model_predictions_accessed=False,
                  expected_counts=expected, expected_id0=0, sources_sha256={relative(path): sha(path) for path in inputs},
                  files_sha256=file_hashes)
    save(FINAL / "freeze.json", freeze)
    print("Stage 3 frozen:", freeze["selected"], sample, flush=True)
    print("Freeze SHA256:", sha(FINAL / "freeze.json"), flush=True)


if __name__ == "__main__":
    main()

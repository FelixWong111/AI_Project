"""Prepare Final38 report figures from saved results and existing split records."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/stage3/stage3_final/20261210-seed42"
DATA = ROOT / "datasets/mechanical_components_v2/stage3_final"
STUDY = ROOT / "docs/stage3/reference_improved"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids(path):
    return {row["image_id"] for row in read(path)}


def main():
    test_ids = ids(DATA / "stage3_manifest.csv")
    records = [ROOT / name for name in (
        "datasets/mechanical_components_v2/manifests/train.csv",
        "datasets/mechanical_components_v2/manifests/validation.csv",
        "data/stage3/unet/dataset_v002/splits/split_v002/train.csv",
        "data/stage3/unet/dataset_v002/splits/split_v002/val.csv",
        "results/baseline3_v2_experiment/size_repair_v2/dimension_development_values.csv",
        "docs/stage3/unet/semantic_background_subtraction/results/semantic-20261207/development_polygons.csv",
        "docs/stage3/unet/semantic_background_subtraction/results/semantic-20261207/development_system.csv",
    )]
    selection = read(STUDY / "candidate_comparison.csv")
    selected = load(STUDY / "frozen_improved_manifest.json")
    construction = load(DATA / "freeze.json")
    checks = {
        "training_and_fitting_member_separation": all(not (test_ids & ids(p)) for p in records),
        "selection_inputs": {r["dataset"] for r in selection} == {"Val80", "Stage2 Test30"},
        "selection_excludes_prior_test_scores": selected["old_reserved_scores_used"] is False,
        "frozen_improved": selected["scheme"] == "C" and selected["name"] == "H3 + P1",
        "prediction_independent_sampling": construction["model_predictions_accessed"] is False,
        "same_test_roster": all(ids(RUN / m / "images.csv") == test_ids for m in ("reference", "improved")),
        "condition_support": Counter(r["condition"] for r in read(DATA / "stage3_manifest.csv"))
                             == {"normal": 30, "crowded": 4, "edge": 4},
    }
    if not all(checks.values()):
        raise ValueError(f"Protocol record checks failed: {checks}")
    rows = read(RUN / "metrics_summary.csv")
    index = {(r["scheme"], r["dataset"]): r for r in rows}
    if len(rows) != 8 or set(index) != {(m, s) for m in ("A", "C") for s in ("overall", "normal", "crowded", "edge")}:
        raise ValueError("Incomplete paired condition metrics")
    truth = {r["image_id"]: r for r in read(DATA / "ground_truth_images.csv")}
    for mode, folder in (("A", "reference"), ("C", "improved")):
        cases = {r["image_id"]: r for r in read(RUN / folder / "images.csv")}
        for row in (r for r in rows if r["scheme"] == mode):
            names = [n for n in test_ids if row["dataset"] in ("overall", truth[n]["condition"])]
            correct = sum(cases[n]["status"] == truth[n]["ground_truth_label"] for n in names)
            if correct / len(names) != float(row["accuracy"]):
                raise ValueError(f"Saved metrics disagree with predictions: {row}")

    colors = ("#4b637c", "#197c73")
    labels = ("Frozen Baseline3 v2", "H3 + P1")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    folder = RUN / "figures"
    folder.mkdir(exist_ok=True)
    outputs = []

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            target = folder / f"{name}.{extension}"
            fig.savefig(target, dpi=180, bbox_inches="tight")
            outputs.append(target)
        plt.close(fig)

    scopes = ("overall", "normal", "crowded", "edge")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, mode in enumerate(("A", "C")):
        values = [100 * float(index[mode, s]["accuracy"]) for s in scopes]
        bars = ax.bar(np.arange(4) + (j - .5) * .35, values, .35, label=labels[j], color=colors[j])
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], fontsize=9, padding=3)
    ax.set(xticks=np.arange(4), xticklabels=["Overall (38)", "Normal (30)", "Crowded (4)", "Edge (4)"],
           ylabel="All-input accuracy (%)", ylim=(0, 115), title="Stage3 Final38 — Paired accuracy")
    ax.legend(loc="upper center", ncols=2, frameon=False)
    save(fig, "condition_accuracy")

    fig, ax = plt.subplots(figsize=(8, 4))
    base = np.zeros(2)
    for key, label, color in (("correct_pass", "Correct PASS", "#197c73"), ("correct_fail", "Correct FAIL", "#679da8"),
                              ("false_fail", "False FAIL", "#c86c50"), ("review", "REVIEW", "#e2b34d")):
        values = np.array([int(index[m, "overall"][key]) for m in ("A", "C")])
        bars = ax.barh(labels, values, left=base, label=label, color=color)
        ax.bar_label(bars, labels=[str(v) for v in values], label_type="center", color="#15222a")
        base += values
    ax.set(xlim=(0, 38), xlabel="Images", title="Final38 decisions — False PASS = 0 for both systems")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncols=4, frameon=False)
    save(fig, "decisions")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for j, mode in enumerate(("A", "C")):
        values = [float(index[mode, "overall"][k]) for k in ("median_ms", "p95_ms")]
        bars = ax.bar(np.arange(2) + (j - .5) * .35, values, .35, label=labels[j], color=colors[j])
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=10)
    ax.set(xticks=[0, 1], xticklabels=["Median", "P95"], ylabel="Offline processing latency (ms)",
           ylim=(0, 1400), title="Final38 offline processing cost")
    ax.legend(frameon=False)
    save(fig, "offline_latency")

    inputs = [RUN / f for f in ("metrics_summary.csv", "object_metrics.csv", "counting_metrics.csv",
                                "paired_cases.csv", "run_config.json", "execution_receipt.json")]
    inputs += [RUN / m / f for m in ("reference", "improved") for f in ("images.csv", "objects.csv", "counts.csv")]
    inputs += records + [STUDY / "candidate_comparison.csv", STUDY / "frozen_improved_manifest.json", DATA / "freeze.json"]
    manifest = dict(dataset="Stage3 Final38", reference="Frozen Baseline3 v2", improved="H3 + P1",
                    independent_test_protocol="COMPLETED" if all(checks.values()) else "INCOMPLETE",
                    formal_offline_evaluation="COMPLETED", record_checks=checks,
                    optional_engineering_validation=["P1 hole-residual stress test"],
                    inputs_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
                    figures_sha256={p.relative_to(RUN).as_posix(): digest(p) for p in outputs},
                    generator=Path(__file__).relative_to(ROOT).as_posix(), generator_sha256=digest(Path(__file__)))
    (RUN / "output_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Record checks passed; metrics match saved predictions; prepared {len(outputs)} figure files.")


if __name__ == "__main__":
    main()

# Mechanical Component Inspection - Stage 3 delivery

Four real registered systems: baseline1 (HOG + StandardScaler + MLP), baseline2 (frozen ResNet18 + logistic regression), baseline3 (frozen YOLO + size_repair_v2 + foreground), final (H3 + P1 with U-Net C seed123). The shared GUI/CLI is operational. Physical calibration, official live performance, rig photographs and backup video remain PENDING.

## Get the repository and assets

```powershell
git clone --branch p07/system-integration https://github.com/FelixWong111/AI_Project.git
cd AI_Project
git lfs install
git lfs pull
```

GitHub is the single source for the formal datasets and weights; image/model LFS objects must download, not remain pointer files. No private local path or separately requested cloud folder is needed for the current formal runtime. File sizes and content hashes are recorded by Git LFS, the model registry and dataset manifests. Check availability with scripts/check_delivery.py after environment installation. Retired source packages stay outside daily runtime paths; historical command logs retain their original execution paths.

## Environment

Use Python 3.11 x64 and a compatible NVIDIA CUDA driver (the verified workstation uses Python 3.11.14 and RTX 4060 Laptop GPU).

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
python -B scripts/check_delivery.py
```

No virtual environment is submitted. Baseline1/2 use CPU; frozen Baseline3/Final settings use cuda:0. Errors are explicit, with no simulated fallback. requirements-p04/p05 remain compatibility install entries.

## Directory and data layout

| Path | Purpose |
| --- | --- |
| [src](src/) | Production adapters, common inference, geometry, segmentation and evaluation |
| [models/release](models/release/) | Three unchanged baselines and canonical Final U-Net weight |
| [config](config/) | Registry, fixed work order and frozen algorithm settings |
| [datasets/mechanical_components_v2](datasets/mechanical_components_v2/) | Canonical Train360, Val80, Stage2 Test30, Final38, specialty images and ruler evidence |
| [data/stage3/unet/dataset_v002](data/stage3/unet/dataset_v002/) | 147 accepted polygon instances, 127/20 frozen split; source images point to canonical datasets |
| [scripts](scripts/) / [tools](tools/) | Training, conversion, evaluation, live calibration and checks |
| [results](results/) | Original predictions, metrics, ablations and integration evidence |
| [review](review/) | Stage2 and Final decision records |
| [docs/stage3](docs/stage3/) | Research sources, negative trials, cases and report evidence |
| [tests](tests/) | Automated tests; synthetic fixtures are not experimental results |

Do not rearrange image identities or labels. Ground truth is separate from expected_counts. The common order is IDs 1-5 each one; ID0 always has expected count zero. Baseline1/2 reject other legal orders with UNSUPPORTED_COUNTS and null prediction fields. Baseline3/Final accept legal custom orders, retaining observations when rejudging. Confirmed ID0 forces FAIL. Rule-derived image scores are null; object confidence is not a calibrated PASS probability.

## GUI and batch

```powershell
python -B app.py --model final --camera 0 --capture-backend dshow
python -B app.py --model baseline1 --image IMAGE_PATH
python -B predict.py --input_dir TEST_FOLDER --model final --output_dir NEW_RESULTS --counts_file expected_counts.json
```

Keys 1-4 and model buttons select all systems. Snapshot/record, source selection, work-order editing and diagnostics remain available. [Operations](docs/ui_operations.md). Batch writes images.csv, objects.csv/counts.csv for object-capable models, run_config.json and diagnostic evidence. Use a new output directory per run.

## Reproduce the formal Final38 comparison

Final38: 30 Normal, 4 Crowded, 4 Edge; 19 PASS/19 FAIL; 188 ground-truth boxes. Frozen Baseline3 v2: 34/38 (89.47%); H3 + P1: 35/38 (92.11%). False PASS zero, count-vector accuracy 36/38 for both. REVIEW remains in the all-input denominator.

```powershell
python -B scripts/check_delivery.py
python -B predict.py --input_dir datasets/mechanical_components_v2/stage3_final/images --model baseline3 --output_dir outputs/my_final38/baseline3 --counts_file datasets/mechanical_components_v2/stage3_final/expected_counts.json --record-timing
python -B predict.py --input_dir datasets/mechanical_components_v2/stage3_final/images --model final --output_dir outputs/my_final38/final --counts_file datasets/mechanical_components_v2/stage3_final/expected_counts.json --record-timing
python -B scripts/verify_final_production.py --output outputs/my_final38
python -B -m src.evaluator --ground-truth-images datasets/mechanical_components_v2/stage3_final/ground_truth_images.csv --ground-truth-objects datasets/mechanical_components_v2/stage3_final/ground_truth_objects.csv --expected-counts datasets/mechanical_components_v2/stage3_final/expected_counts.json --predictions-dir outputs/my_final38/final --output-dir outputs/my_final38/final_metrics
```

The existing evaluator also reports decided-only subsets; use the all-38 consistency check for the published overall accuracy/count rate. [Original paired results](results/stage3/stage3_final/20261210-seed42/report.md), [production acceptance](results/integration/final_production_20261211/acceptance.json), [case consistency](results/integration/final_production_20261211/consistency.json). This cleanup reuses those genuine runs; it does not change their scores. The archived research runner pins its original source snapshot and should be reproduced at its recorded revision, not by rewriting historical hashes to accept later software changes.

## Live preflight, calibration and formal timing

```powershell
python -B scripts/benchmark_live.py --preflight --camera 0 --capture-backend dshow --models baseline1 baseline2 baseline3 final --frames 5 --warmup 3 --display
python -B scripts/calibrate_live.py capture --output config/live/lab_camo_720 --camera 0 --width 1280 --height 720 --capture-backend dshow
```

Follow [the capture and fit steps](docs/live_benchmark.md): record real ruler spans, five independent work-area checks and empty background. Both GUI and benchmark load the generated config/live/lab_camo_720/p07_live.json. Frozen photo calibration remains unchanged and does not automatically apply to Camo.

```powershell
python -B app.py --model final --camera 0 --config config/live/lab_camo_720/p07_live.json
# Close app.py before the formal benchmark.
python -B scripts/benchmark_live.py --config config/live/lab_camo_720/p07_live.json --camera 0 --capture-backend dshow --models baseline3 final --frames 100 --warmup 20 --display
```

Preflight is connectivity-only, never official latency. Official timing spans new-frame availability through GPU completion and display-update calls; at least 20 valid new frames/system are required. Offline time is separate. Current physical acceptance and official live timing are NOT_VERIFIED/NOT_RUN. Final runtime scale/specimen/tolerance acceptance must be checked on the actual rig.

## Stage 3 Submission Index (Project-Man.pdf pp. 13-15)

| Required material | Repository location / status |
| --- | --- |
| Source, requirements, batch contract | [src](src/), [requirements](requirements.txt), app.py, predict.py |
| Three unchanged baselines and final model | [registry](config/model_registry.json), [release assets](models/release/) |
| Mapping, split IDs and annotations/converters | datasets/mechanical_components_v2/{manifests,public,annotations,stage3_final}; data/stage3/unet/dataset_v002; src/data; scripts/stage3/unet |
| Independent test image/object GT and expected orders | [Final38](datasets/mechanical_components_v2/stage3_final/), public/stage2_test/ |
| Raw predictions and formal metrics | [Final38 run](results/stage3/stage3_final/20261210-seed42/), [Stage2 comparison](results/p08_stage2_final/) |
| Manual Oracle | [Oracle](docs/stage3/geometry_oracle/), results/stage3/geometry_oracle/ |
| U-Net training, curves and direct replacement | [Training study](docs/stage3/unet/experiment_v002_report.md), outputs/stage3/unet/runs/, results/stage3/unet_system_ablation/ |
| H3/P1, unsuccessful alternatives, failure cases | [Research evidence](docs/stage3/research_evidence.md), docs/stage3/unet/, docs/stage3/reference_improved/instance_ownership/ |
| Initial and Final decision records (one page each) | [Stage2](review/decision_stage2.md), [Final](review/decision_final.md); original provenance retained |
| Software acceptance | [Integration records](results/integration/final_production_20261211/) |
| Rig photographs and backup video | [Photographs](docs/assets/rig_photos/), [video](docs/assets/demo_video/) - PENDING |
| Formal live comparison | results/live_benchmark/<accepted_run_id>/ - PENDING; preflight/failed runs are not substitutes |
| Group/individual submissions | Group report <=15 pages, individual report <=2 pages, contribution feedback separately; P08/team completion pending |

Preserve genuine failures and research limitations. The remaining work is the calibrated live acceptance, official timing, rig media, final report/presentation and member-confirmed individual contributions. No intermediate full reproduction ZIP is maintained.
